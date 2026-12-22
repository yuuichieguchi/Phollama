#include "phollama/moe_coactivation.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <unordered_set>

#if defined(__linux__) && defined(PHOLLAMA_HAS_IO_URING)
#include <liburing.h>
#endif

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace phollama {

namespace {

uint64_t fnv1a_update(uint64_t h, const void* data, size_t n) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

uint64_t make_pair_key_unordered(uint32_t a, uint32_t b) {
    if (a > b) std::swap(a, b);
    return (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
}

uint64_t make_pair_key_ordered(uint32_t prev_e, uint32_t next_e) {
    return (static_cast<uint64_t>(prev_e) << 32) | static_cast<uint64_t>(next_e);
}

template <typename T>
void append_pod(std::vector<uint8_t>& buf, const T& v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    buf.insert(buf.end(), p, p + sizeof(T));
}

template <typename T>
bool read_pod(const uint8_t* data, size_t size, size_t& off, T& out) {
    if (off + sizeof(T) > size) return false;
    std::memcpy(&out, data + off, sizeof(T));
    off += sizeof(T);
    return true;
}

} // namespace

MoeCoactivationTracker::MoeCoactivationTracker(float decay, size_t max_edges_per_key)
    : decay_(std::clamp(decay, 0.5f, 0.9999f)),
      max_edges_per_key_(std::max<size_t>(4, max_edges_per_key)) {}

void MoeCoactivationTracker::decay_and_prune_locked(LayerState& st) {
    for (auto it = st.freq.begin(); it != st.freq.end();) {
        it->second *= decay_;
        if (it->second < 1e-4f) it = st.freq.erase(it);
        else ++it;
    }
    for (auto it = st.intra_edges.begin(); it != st.intra_edges.end();) {
        it->second *= decay_;
        if (it->second < 1e-4f) it = st.intra_edges.erase(it);
        else ++it;
    }
    for (auto it = st.cross_edges.begin(); it != st.cross_edges.end();) {
        it->second *= decay_;
        if (it->second < 1e-4f) it = st.cross_edges.erase(it);
        else ++it;
    }
    const size_t cap = max_edges_per_key_ * 64u;
    if (st.intra_edges.size() > cap) {
        std::vector<std::pair<uint64_t, float>> items(st.intra_edges.begin(), st.intra_edges.end());
        std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
            return a.second > b.second;
        });
        st.intra_edges.clear();
        for (size_t i = 0; i < std::min(cap / 2, items.size()); ++i) {
            st.intra_edges.insert(items[i]);
        }
    }
    if (st.cross_edges.size() > cap) {
        std::vector<std::pair<uint64_t, float>> items(st.cross_edges.begin(), st.cross_edges.end());
        std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
            return a.second > b.second;
        });
        st.cross_edges.clear();
        for (size_t i = 0; i < std::min(cap / 2, items.size()); ++i) {
            st.cross_edges.insert(items[i]);
        }
    }
}

void MoeCoactivationTracker::record_layer_selection(uint32_t layer,
                                                    const std::vector<uint32_t>& active_experts) {
    if (active_experts.empty()) return;
    std::lock_guard<std::mutex> lock(mutex_);
    LayerState& st = layers_[layer];
    ++total_obs_;
    if ((total_obs_ % 256u) == 0u) {
        decay_and_prune_locked(st);
    }

    for (uint32_t e : active_experts) {
        st.freq[e] += 1.0f;
    }
    for (size_t i = 0; i < active_experts.size(); ++i) {
        for (size_t j = i + 1; j < active_experts.size(); ++j) {
            if (active_experts[i] == active_experts[j]) continue;
            st.intra_edges[make_pair_key_unordered(active_experts[i], active_experts[j])] += 1.0f;
        }
    }
    if (last_layer_ + 1 == layer && !last_experts_.empty()) {
        for (uint32_t pe : last_experts_) {
            for (uint32_t ne : active_experts) {
                st.cross_edges[make_pair_key_ordered(pe, ne)] += 1.0f;
            }
        }
    }
    last_layer_ = layer;
    last_experts_ = active_experts;
}

void MoeCoactivationTracker::record_layer_selection_batch(uint32_t layer,
                                                          const int32_t* ids,
                                                          size_t n_ids,
                                                          int32_t n_used) {
    if (!ids || n_ids == 0 || n_used <= 0) return;
    const size_t k = static_cast<size_t>(n_used);
    const size_t n_tok = n_ids / k;
    if (n_tok == 0) return;

    std::lock_guard<std::mutex> lock(mutex_);
    LayerState& st = layers_[layer];
    for (size_t t = 0; t < n_tok; ++t) {
        const int32_t* row = ids + t * k;
        ++total_obs_;
        if ((total_obs_ % 256u) == 0u) {
            decay_and_prune_locked(st);
        }
        for (size_t i = 0; i < k; ++i) {
            if (row[i] < 0) continue;
            const uint32_t e = static_cast<uint32_t>(row[i]);
            st.freq[e] += 1.0f;
            for (size_t j = i + 1; j < k; ++j) {
                if (row[j] < 0 || row[i] == row[j]) continue;
                st.intra_edges[make_pair_key_unordered(e, static_cast<uint32_t>(row[j]))] += 1.0f;
            }
        }
        if (last_layer_ + 1 == layer && !last_experts_.empty()) {
            for (uint32_t pe : last_experts_) {
                for (size_t i = 0; i < k; ++i) {
                    if (row[i] < 0) continue;
                    st.cross_edges[make_pair_key_ordered(pe, static_cast<uint32_t>(row[i]))] += 1.0f;
                }
            }
        }
        last_experts_.clear();
        last_experts_.reserve(k);
        for (size_t i = 0; i < k; ++i) {
            if (row[i] >= 0) last_experts_.push_back(static_cast<uint32_t>(row[i]));
        }
        last_layer_ = layer;
    }
}

std::vector<uint32_t> MoeCoactivationTracker::predict_next_layer(
    uint32_t next_layer,
    const std::vector<uint32_t>& prev_layer_active_experts,
    size_t budget) const {
    if (budget == 0) return {};
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = layers_.find(next_layer);
    if (it == layers_.end()) return {};
    const LayerState& st = it->second;

    std::unordered_set<uint32_t> prev_set(prev_layer_active_experts.begin(), prev_layer_active_experts.end());
    std::unordered_map<uint32_t, float> scores;
    if (!prev_set.empty()) {
        for (const auto& [key, w] : st.cross_edges) {
            uint32_t pe = static_cast<uint32_t>(key >> 32);
            uint32_t ne = static_cast<uint32_t>(key & 0xFFFFFFFFu);
            if (prev_set.count(pe) > 0) {
                scores[ne] += w;
            }
        }
    }
    if (scores.size() < budget) {
        for (const auto& [e, f] : st.freq) {
            if (scores.count(e) == 0) {
                scores[e] = f * 0.01f;
            }
        }
    }

    std::vector<std::pair<uint32_t, float>> ranked(scores.begin(), scores.end());
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first < b.first;
    });

    std::vector<uint32_t> out;
    out.reserve(std::min(budget, ranked.size()));
    for (size_t i = 0; i < std::min(budget, ranked.size()); ++i) {
        out.push_back(ranked[i].first);
    }
    return out;
}

std::vector<uint32_t> MoeCoactivationTracker::predict_coactivated(
    uint32_t layer,
    const std::vector<uint32_t>& active_experts,
    size_t budget) const {
    if (budget == 0) return {};
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = layers_.find(layer);
    if (it == layers_.end()) return {};
    const LayerState& st = it->second;

    std::unordered_set<uint32_t> active_set(active_experts.begin(), active_experts.end());
    std::unordered_map<uint32_t, float> scores;

    for (const auto& [key, w] : st.intra_edges) {
        uint32_t a = static_cast<uint32_t>(key >> 32);
        uint32_t b = static_cast<uint32_t>(key & 0xFFFFFFFFu);
        bool has_a = active_set.count(a) > 0;
        bool has_b = active_set.count(b) > 0;
        if (has_a && !has_b) scores[b] += w;
        else if (has_b && !has_a) scores[a] += w;
    }

    std::vector<std::pair<uint32_t, float>> ranked(scores.begin(), scores.end());
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first < b.first;
    });

    std::vector<uint32_t> out;
    out.reserve(std::min(budget, ranked.size()));
    for (size_t i = 0; i < std::min(budget, ranked.size()); ++i) {
        out.push_back(ranked[i].first);
    }
    return out;
}

std::vector<uint32_t> MoeCoactivationTracker::seed_hot_experts(uint32_t layer, size_t budget) const {
    if (budget == 0) return {};
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = layers_.find(layer);
    if (it == layers_.end()) return {};
    std::vector<std::pair<uint32_t, float>> ranked(it->second.freq.begin(), it->second.freq.end());
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first < b.first;
    });
    std::vector<uint32_t> out;
    out.reserve(std::min(budget, ranked.size()));
    for (size_t i = 0; i < std::min(budget, ranked.size()); ++i) {
        out.push_back(ranked[i].first);
    }
    return out;
}

bool MoeCoactivationTracker::save_to_file(const std::string& path) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<uint8_t> body;
    uint32_t n_layers = static_cast<uint32_t>(layers_.size());
    append_pod(body, n_layers);
    append_pod(body, total_obs_);

    for (const auto& [lid, st] : layers_) {
        append_pod(body, lid);
        uint32_t n_freq = static_cast<uint32_t>(st.freq.size());
        uint32_t n_intra = static_cast<uint32_t>(st.intra_edges.size());
        uint32_t n_cross = static_cast<uint32_t>(st.cross_edges.size());
        append_pod(body, n_freq);
        append_pod(body, n_intra);
        append_pod(body, n_cross);
        for (const auto& [e, v] : st.freq) {
            append_pod(body, e);
            append_pod(body, v);
        }
        for (const auto& [k, v] : st.intra_edges) {
            append_pod(body, k);
            append_pod(body, v);
        }
        for (const auto& [k, v] : st.cross_edges) {
            append_pod(body, k);
            append_pod(body, v);
        }
    }

    uint64_t checksum = fnv1a_update(14695981039346656037ULL, body.data(), body.size());
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    const char magic[4] = {'P', 'H', 'C', 'A'};
    uint32_t version = 1;
    uint64_t body_len = body.size();
    ofs.write(magic, 4);
    ofs.write(reinterpret_cast<const char*>(&version), sizeof(version));
    ofs.write(reinterpret_cast<const char*>(&body_len), sizeof(body_len));
    ofs.write(reinterpret_cast<const char*>(&checksum), sizeof(checksum));
    ofs.write(reinterpret_cast<const char*>(body.data()), static_cast<std::streamsize>(body.size()));
    return static_cast<bool>(ofs);
}

bool MoeCoactivationTracker::load_from_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    char magic[4]{};
    uint32_t version = 0;
    uint64_t body_len = 0;
    uint64_t stored_ck = 0;
    if (!ifs.read(magic, 4) || std::memcmp(magic, "PHCA", 4) != 0) return false;
    if (!ifs.read(reinterpret_cast<char*>(&version), sizeof(version)) || version != 1) return false;
    if (!ifs.read(reinterpret_cast<char*>(&body_len), sizeof(body_len)) || body_len > 256ULL * 1024 * 1024) return false;
    if (!ifs.read(reinterpret_cast<char*>(&stored_ck), sizeof(stored_ck))) return false;
    std::vector<uint8_t> body(static_cast<size_t>(body_len));
    if (body_len > 0 && !ifs.read(reinterpret_cast<char*>(body.data()), static_cast<std::streamsize>(body_len))) {
        return false;
    }
    uint64_t actual_ck = fnv1a_update(14695981039346656037ULL, body.data(), body.size());
    if (actual_ck != stored_ck) return false;

    size_t off = 0;
    uint32_t n_layers = 0;
    uint64_t total_obs = 0;
    if (!read_pod(body.data(), body.size(), off, n_layers) ||
        !read_pod(body.data(), body.size(), off, total_obs)) {
        return false;
    }
    std::unordered_map<uint32_t, LayerState> parsed;
    for (uint32_t i = 0; i < n_layers; ++i) {
        uint32_t lid = 0, nf = 0, ni = 0, nc = 0;
        if (!read_pod(body.data(), body.size(), off, lid) ||
            !read_pod(body.data(), body.size(), off, nf) ||
            !read_pod(body.data(), body.size(), off, ni) ||
            !read_pod(body.data(), body.size(), off, nc)) {
            return false;
        }
        LayerState st;
        for (uint32_t j = 0; j < nf; ++j) {
            uint32_t e = 0;
            float v = 0.0f;
            if (!read_pod(body.data(), body.size(), off, e) ||
                !read_pod(body.data(), body.size(), off, v)) return false;
            st.freq[e] = v;
        }
        for (uint32_t j = 0; j < ni; ++j) {
            uint64_t k = 0;
            float v = 0.0f;
            if (!read_pod(body.data(), body.size(), off, k) ||
                !read_pod(body.data(), body.size(), off, v)) return false;
            st.intra_edges[k] = v;
        }
        for (uint32_t j = 0; j < nc; ++j) {
            uint64_t k = 0;
            float v = 0.0f;
            if (!read_pod(body.data(), body.size(), off, k) ||
                !read_pod(body.data(), body.size(), off, v)) return false;
            st.cross_edges[k] = v;
        }
        parsed[lid] = std::move(st);
    }

    std::lock_guard<std::mutex> lock(mutex_);
    layers_ = std::move(parsed);
    total_obs_ = total_obs;
    return true;
}

size_t MoeCoactivationTracker::layer_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return layers_.size();
}

uint64_t MoeCoactivationTracker::total_observations() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return total_obs_;
}

void MoeCoactivationTracker::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    layers_.clear();
    last_experts_.clear();
    last_layer_ = UINT32_MAX;
    total_obs_ = 0;
}

bool io_uring_backend_available() noexcept {
#if defined(__linux__) && defined(PHOLLAMA_HAS_IO_URING)
    return true;
#else
    return false;
#endif
}

bool read_file_batch_async_or_pread(const std::string& path,
                                    std::vector<BatchReadItem>& items,
                                    std::string* err_out) {
    if (items.empty()) return true;
#if defined(_WIN32)
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        if (err_out) *err_out = "Failed to open file: " + path;
        return false;
    }
    for (auto& it : items) {
        ifs.clear();
        ifs.seekg(static_cast<std::streamoff>(it.offset), std::ios::beg);
        ifs.read(static_cast<char*>(it.dst), static_cast<std::streamsize>(it.length));
        it.bytes_read = static_cast<int64_t>(ifs.gcount());
    }
    return true;
#else
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (err_out) *err_out = "Failed to open file: " + path;
        return false;
    }
#if defined(__linux__) && defined(PHOLLAMA_HAS_IO_URING)
    constexpr unsigned kRingDepth = 64u;
    struct io_uring ring{};
    if (io_uring_queue_init(kRingDepth, &ring, 0) == 0) {
        bool ok = true;
        size_t base = 0;
        while (base < items.size()) {
            const size_t cnt = std::min<size_t>(kRingDepth, items.size() - base);
            size_t submitted = 0;
            for (size_t k = 0; k < cnt; ++k) {
                struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
                if (!sqe) break;
                const size_t idx = base + k;
                io_uring_prep_read(sqe, fd, items[idx].dst, static_cast<unsigned>(items[idx].length),
                                   static_cast<__u64>(items[idx].offset));
                io_uring_sqe_set_data(sqe, reinterpret_cast<void*>(static_cast<uintptr_t>(idx)));
                ++submitted;
            }
            if (submitted == 0) {
                ok = false;
                break;
            }
            io_uring_submit(&ring);
            for (size_t completed = 0; completed < submitted; ++completed) {
                struct io_uring_cqe* cqe = nullptr;
                if (io_uring_wait_cqe(&ring, &cqe) == 0 && cqe) {
                    size_t idx = static_cast<size_t>(reinterpret_cast<uintptr_t>(io_uring_cqe_get_data(cqe)));
                    int32_t res = cqe->res;
                    io_uring_cqe_seen(&ring, cqe);
                    if (idx < items.size()) {
                        if (res == static_cast<int32_t>(items[idx].length)) {
                            items[idx].bytes_read = static_cast<int64_t>(res);
                        } else if (res >= 0 && static_cast<size_t>(res) < items[idx].length) {
                            // Complete any short read cleanly via pread loop
                            size_t done = static_cast<size_t>(res);
                            uint8_t* dst = static_cast<uint8_t*>(items[idx].dst);
                            while (done < items[idx].length) {
                                ssize_t nr = ::pread(fd, dst + done, items[idx].length - done,
                                                     static_cast<off_t>(items[idx].offset + done));
                                if (nr < 0 && errno == EINTR) continue;
                                if (nr <= 0) break;
                                done += static_cast<size_t>(nr);
                            }
                            items[idx].bytes_read = static_cast<int64_t>(done);
                        } else {
                            items[idx].bytes_read = static_cast<int64_t>(res);
                            ok = false;
                        }
                    }
                }
            }
            base += submitted;
        }
        io_uring_queue_exit(&ring);
        ::close(fd);
        if (!ok && err_out) *err_out = "io_uring read failed on: " + path;
        return ok;
    }
#endif
    bool ok = true;
    for (auto& it : items) {
        size_t done = 0;
        uint8_t* dst = static_cast<uint8_t*>(it.dst);
        bool item_err = false;
        while (done < it.length) {
            ssize_t nr = ::pread(fd, dst + done, it.length - done, static_cast<off_t>(it.offset + done));
            if (nr < 0 && errno == EINTR) continue;
            if (nr < 0) {
                item_err = true;
                break;
            }
            if (nr == 0) break;
            done += static_cast<size_t>(nr);
        }
        it.bytes_read = item_err ? -1 : static_cast<int64_t>(done);
        if (item_err) ok = false;
    }
    ::close(fd);
    if (!ok && err_out) *err_out = "pread failed on: " + path;
    return ok;
#endif
}

} // namespace phollama
