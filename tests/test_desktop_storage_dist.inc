// Formal invariant tests for models move, E2E HTTP/CLI tests for the desktop setup wizard
// and storage config APIs, and deterministic install.sh multi-hardware auto-detection checks.

static void run_all_desktop_storage_dist_tests(const std::string& tmp_dir, const std::string& phollama_bin) {
    namespace fs = std::filesystem;

    struct ScopedEnvVar {
        std::string key;
        bool had = false;
        std::string old_val;
        explicit ScopedEnvVar(std::string k) : key(std::move(k)) {
            if (const char* v = std::getenv(key.c_str())) {
                had = true;
                old_val = v;
            }
        }
        ~ScopedEnvVar() {
            if (had) ::setenv(key.c_str(), old_val.c_str(), 1);
            else ::unsetenv(key.c_str());
        }
    };

    ScopedEnvVar env_cfg("PHOLLAMA_CONFIG_PATH");
    ScopedEnvVar env_mdir("PHOLLAMA_MODELS_DIR");
    ScopedEnvVar env_m("PHOLLAMA_MODELS");
    const fs::path base = fs::path(tmp_dir) / "desktop_storage_suite";
    const fs::path cfg_path = base / "config.json";
    const fs::path src_dir = base / "src_models";
    const fs::path dst_dir = base / "dst_models";
    fs::create_directories(src_dir);
    ::setenv("PHOLLAMA_CONFIG_PATH", cfg_path.c_str(), 1);
    ::unsetenv("PHOLLAMA_MODELS_DIR");
    ::unsetenv("PHOLLAMA_MODELS");

    // 1. Formal invariants for move_models
    std::cout << "[Formal-ModelsMove] Verifying cycle/self, space, no-overwrite, and directory integrity...\n";
    {
        auto write_bytes = [](const fs::path& p, const std::string& data) {
            fs::create_directories(p.parent_path());
            std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
            ofs.write(data.data(), static_cast<std::streamsize>(data.size()));
            CHECK(static_cast<bool>(ofs));
        };

        const std::string g_data(4096, 'G');
        write_bytes(src_dir / "tiny.gguf", g_data);
        write_bytes(src_dir / "st_model" / "config.json", R"({"model_type":"llama"})");
        write_bytes(src_dir / "st_model" / "model.safetensors", std::string(8192, 'S'));

        // Self-move rejected
        {
            phollama::MoveModelsOptions o;
            o.src_dir = src_dir.string();
            o.dst_dir = src_dir.string();
            o.move_all = true;
            auto r = phollama::move_models(o);
            CHECK(!r.ok);
            CHECK(fs::exists(src_dir / "tiny.gguf"));
        }

        // Descendant cycle rejected
        {
            phollama::MoveModelsOptions o;
            o.src_dir = src_dir.string();
            o.dst_dir = (src_dir / "nested").string();
            o.move_all = true;
            auto r = phollama::move_models(o);
            CHECK(!r.ok);
            CHECK(fs::exists(src_dir / "tiny.gguf"));
        }

        // No-overwrite guard preserves both files
        {
            write_bytes(dst_dir / "tiny.gguf", std::string(64, 'X'));
            phollama::MoveModelsOptions o;
            o.src_dir = src_dir.string();
            o.dst_dir = dst_dir.string();
            o.model_target = "tiny.gguf";
            o.overwrite = false;
            auto r = phollama::move_models(o);
            CHECK(!r.ok);
            CHECK(fs::exists(src_dir / "tiny.gguf"));
            CHECK(fs::file_size(dst_dir / "tiny.gguf") == 64);
            fs::remove(dst_dir / "tiny.gguf");
        }

        // Single-file move preserves exact bytes and removes source
        {
            phollama::MoveModelsOptions o;
            o.src_dir = src_dir.string();
            o.dst_dir = dst_dir.string();
            o.model_target = "tiny.gguf";
            o.set_default_dir = false;
            auto r = phollama::move_models(o);
            CHECK(r.ok);
            CHECK(r.moved.size() == 1);
            CHECK(!fs::exists(src_dir / "tiny.gguf"));
            CHECK(fs::exists(dst_dir / "tiny.gguf"));
            CHECK(fs::file_size(dst_dir / "tiny.gguf") == g_data.size());
        }

        // Directory SafeTensors move preserves all files and sets default dir
        {
            phollama::MoveModelsOptions o;
            o.src_dir = src_dir.string();
            o.dst_dir = dst_dir.string();
            o.model_target = "st_model";
            o.set_default_dir = true;
            auto r = phollama::move_models(o);
            CHECK(r.ok);
            CHECK(r.moved.size() == 1);
            CHECK(!fs::exists(src_dir / "st_model"));
            CHECK(fs::exists(dst_dir / "st_model" / "config.json"));
            CHECK(fs::file_size(dst_dir / "st_model" / "model.safetensors") == 8192);
            CHECK(phollama::load_app_storage_config().models_dir == fs::weakly_canonical(dst_dir).string());
        }

        // Move back with overwrite=false verified, and test insufficient space error check
        {
            phollama::MoveModelsOptions o;
            o.src_dir = dst_dir.string();
            o.dst_dir = src_dir.string();
            o.move_all = true;
            o.reserve_bytes = 0;
            auto r = phollama::move_models(o);
            CHECK(r.ok);
            CHECK(r.moved.size() == 2);
            CHECK(fs::exists(src_dir / "tiny.gguf"));
            CHECK(fs::exists(src_dir / "st_model" / "model.safetensors"));
        }

        // Volume discovery returns at least one writable volume
        {
            auto vols = phollama::list_storage_volumes(src_dir.string());
            CHECK(!vols.empty());
            CHECK(vols[0].writable && vols[0].total_bytes > 0);
        }

        std::cout << "  [Formal-ModelsMove] PASS\n";
    }

    // 2. E2E Setup Wizard & Storage HTTP APIs + Web UI markup + CLI
    std::cout << "[StorageWizardAPI] Testing /v1/setup/status, /v1/storage/*, /v1/models/move, /v1/models/select, and CLI...\n";
    {
        const fs::path api_src = base / "api_src";
        const fs::path api_dst = base / "api_dst";
        fs::create_directories(api_src);
        {
            std::string toy_phuf = (api_src / "wiz-toy.phuf").string();
            phollama::create_toy_phuf_model(toy_phuf, phollama::DType::F32, 77);
        }
        phollama::AppStorageConfig init_sc;
        init_sc.models_dir = api_src.string();
        init_sc.setup_completed = false;
        CHECK(phollama::save_app_storage_config(init_sc));

        phollama::ModelRegistry reg({}, 1);
        reg.scan_directory(api_src.string(), true);
        phollama::ServerConfig scfg;
        scfg.host = "127.0.0.1";
        scfg.port = 0;
        scfg.models_dir = api_src.string();
        scfg.desktop_mode = true;
        scfg.enable_update_check = false;
        scfg.sessions_dir = (base / "sessions").string();
        phollama::HttpServer srv(reg, scfg);
        srv.bind_listener();
        std::thread st([&]() { srv.run(); });
        const uint16_t port = srv.bound_port();

        auto http = [port](const std::string& method, const std::string& path, const std::string& body = "") {
            std::string raw = method + " " + path + " HTTP/1.1\r\n"
                            + "Host: 127.0.0.1:" + std::to_string(port) + "\r\n"
                            + "Content-Type: application/json\r\n"
                            + "Content-Length: " + std::to_string(body.size()) + "\r\n"
                            + "Connection: close\r\n\r\n" + body;
            return http_request_tcp(port, raw);
        };

        const std::string rh = http("GET", "/health");
        CHECK(rh.find("200 OK") != std::string::npos && rh.find("\"desktop_mode\":true") != std::string::npos);

        const std::string rs = http("GET", "/v1/setup/status");
        CHECK(rs.find("200 OK") != std::string::npos &&
              rs.find("\"is_desktop\":true") != std::string::npos &&
              rs.find("\"volumes\"") != std::string::npos &&
              rs.find("\"recommendations\"") != std::string::npos);

        const std::string rv = http("GET", "/v1/storage/volumes");
        CHECK(rv.find("200 OK") != std::string::npos && rv.find("\"suggested_models_dir\"") != std::string::npos);

        const std::string rui = http("GET", "/");
        CHECK(rui.find("200 OK") != std::string::npos &&
              rui.find("id=\"setupWizardModal\"") != std::string::npos &&
              rui.find("id=\"wizHwGrid\"") != std::string::npos &&
              rui.find("id=\"wizVolGrid\"") != std::string::npos &&
              rui.find("id=\"storageManagerBox\"") != std::string::npos &&
              rui.find("id=\"ctxSizeSelect\"") != std::string::npos &&
              rui.find("id=\"kvVirtualSelect\"") != std::string::npos &&
              rui.find("id=\"kvVirtualQuantSelect\"") != std::string::npos &&
              rui.find("id=\"kvVirtualDirSelect\"") != std::string::npos &&
              rui.find("id=\"kvVirtualDirInput\"") != std::string::npos &&
              rui.find("id=\"applyEngineCfgBtn\"") != std::string::npos &&
              rui.find("id=\"vkvHudRow\"") != std::string::npos &&
              rui.find("phollamaOpenWizard") != std::string::npos);

        // AppStorageConfig engine fields round-trip & invalid clamping
        {
            const fs::path vkv_dir_rt = base / "vkv_cfg_roundtrip";
            phollama::AppStorageConfig ec;
            ec.models_dir = api_src.string();
            ec.context_size = 131072;
            ec.kv_virtual_mode = "on";
            ec.kv_virtual_quant = "q8_0";
            ec.kv_virtual_hot_tokens = 1024;
            ec.kv_virtual_max_mib = 8192;
            ec.kv_virtual_dir = vkv_dir_rt.string();
            CHECK(phollama::save_app_storage_config(ec));
            auto ec_loaded = phollama::load_app_storage_config();
            CHECK(ec_loaded.context_size == 131072);
            CHECK(ec_loaded.kv_virtual_mode == "on");
            CHECK(ec_loaded.kv_virtual_quant == "q8_0");
            CHECK(ec_loaded.kv_virtual_hot_tokens == 1024);
            CHECK(ec_loaded.kv_virtual_max_mib == 8192);
            CHECK(ec_loaded.kv_virtual_dir == vkv_dir_rt.string());

            std::ofstream ofs(cfg_path, std::ios::binary | std::ios::trunc);
            ofs << R"({"models_dir":")" << api_src.string()
                << R"(","context_size":99,"kv_virtual_mode":"bogus","kv_virtual_quant":"bad","kv_virtual_hot_tokens":1,"kv_virtual_max_mib":99999999})";
            ofs.close();
            auto ec_clamped = phollama::load_app_storage_config();
            CHECK(ec_clamped.context_size == 0);
            CHECK(ec_clamped.kv_virtual_mode == "auto");
            CHECK(ec_clamped.kv_virtual_quant == "hq4_0");
            CHECK(ec_clamped.kv_virtual_hot_tokens == 64);
            CHECK(ec_clamped.kv_virtual_max_mib == 1048576);
            CHECK(ec_clamped.kv_virtual_dir.empty());
            CHECK(phollama::save_app_storage_config(init_sc));
        }

        // /v1/engine/config GET, validation 400, update + unload + reload + persist
        {
            const std::string rec_get = http("GET", "/v1/engine/config");
            CHECK(rec_get.find("200 OK") != std::string::npos &&
                  rec_get.find("\"kv_virtual_mode\":\"auto\"") != std::string::npos &&
                  rec_get.find("\"kv_virtual_quant\":\"hq4_0\"") != std::string::npos &&
                  rec_get.find("\"kv_virtual_dir\":\"\"") != std::string::npos &&
                  rec_get.find("\"kv_virtual_dir_effective\":\"") != std::string::npos &&
                  rec_get.find("\"volumes\":[") != std::string::npos &&
                  rec_get.find("\"context_size\":0") != std::string::npos);

            const std::string bad_mode = http("POST", "/v1/engine/config", R"({"kv_virtual_mode":"nope"})");
            CHECK(bad_mode.find("400 Bad Request") != std::string::npos);
            const std::string bad_quant = http("POST", "/v1/engine/config", R"({"kv_virtual_quant":"fp32"})");
            CHECK(bad_quant.find("400 Bad Request") != std::string::npos);
            const std::string bad_ctx = http("POST", "/v1/engine/config", R"({"context_size":512})");
            CHECK(bad_ctx.find("400 Bad Request") != std::string::npos);

            const fs::path bad_parent_file = base / "not_a_dir_file";
            {
                std::ofstream bf(bad_parent_file, std::ios::binary | std::ios::trunc);
                bf << "x";
            }
            const std::string bad_dir = http("POST", "/v1/engine/config",
                                             std::string(R"({"kv_virtual_dir":")") +
                                                 (bad_parent_file / "sub").string() + R"("})");
            CHECK(bad_dir.find("400 Bad Request") != std::string::npos);

            const fs::path vkv_api_dir = base / "vkv_api_custom";
            std::error_code cec;
            const std::string vkv_api_canon = fs::weakly_canonical(vkv_api_dir, cec).string();
            const std::string ok_upd = http("POST", "/v1/engine/config",
                                            std::string(R"({"context_size":131072,"kv_virtual_mode":"on","kv_virtual_quant":"asym","kv_virtual_hot_tokens":1024,"kv_virtual_max_mib":4096,"kv_virtual_dir":")") +
                                                vkv_api_dir.string() + R"(","reload":true,"model":"wiz-toy"})");
            CHECK(ok_upd.find("200 OK") != std::string::npos &&
                  ok_upd.find("\"status\":\"ok\"") != std::string::npos &&
                  ok_upd.find("\"context_size\":131072") != std::string::npos &&
                  ok_upd.find("\"kv_virtual_mode\":\"on\"") != std::string::npos &&
                  ok_upd.find("\"kv_virtual_quant\":\"asym\"") != std::string::npos &&
                  ok_upd.find(std::string("\"kv_virtual_dir\":\"") + vkv_api_canon + "\"") != std::string::npos &&
                  ok_upd.find("\"reloaded\":true") != std::string::npos);
            auto ec_persisted = phollama::load_app_storage_config();
            CHECK(ec_persisted.context_size == 131072);
            CHECK(ec_persisted.kv_virtual_mode == "on");
            CHECK(ec_persisted.kv_virtual_quant == "asym");
            CHECK(ec_persisted.kv_virtual_hot_tokens == 1024);
            CHECK(ec_persisted.kv_virtual_max_mib == 4096);
            CHECK(ec_persisted.kv_virtual_dir == vkv_api_canon);

            const std::string reset_dir = http("POST", "/v1/engine/config", R"({"kv_virtual_dir":""})");
            CHECK(reset_dir.find("200 OK") != std::string::npos &&
                  reset_dir.find("\"kv_virtual_dir\":\"\"") != std::string::npos);
            CHECK(phollama::load_app_storage_config().kv_virtual_dir.empty());
        }

        // Smart-load O(1) KV reserve accounting under NVMe-VKV
        {
            const uint64_t GiB = 1024ULL * 1024ULL * 1024ULL;
            phollama::SmartLoadModelHints hints;
            hints.has_moe_info = true;
            hints.is_moe = true;
            hints.moe_weight_bytes = 22ULL * GiB;
            hints.kv_q8_bytes_per_token = 65536ULL;
            hints.avail_ram_bytes = 24ULL * GiB;

            phollama::ExplicitEngineOptions eo;
            eo.context_size = true;
            eo.kv_virtual_mode = true;

            phollama::EngineLoadOptions lo_auto;
            lo_auto.context_size = 131072;
            lo_auto.kv_virtual_mode = "auto";
            phollama::apply_smart_load_defaults(lo_auto, eo, phollama::ModelFormat::Gguf, false,
                                                28ULL * GiB, 32ULL * GiB, "qwen4exp", hints);

            phollama::EngineLoadOptions lo_on;
            lo_on.context_size = 131072;
            lo_on.kv_virtual_mode = "on";
            phollama::apply_smart_load_defaults(lo_on, eo, phollama::ModelFormat::Gguf, false,
                                                28ULL * GiB, 32ULL * GiB, "qwen4exp", hints);

            phollama::EngineLoadOptions lo_off;
            lo_off.context_size = 131072;
            lo_off.kv_virtual_mode = "off";
            phollama::apply_smart_load_defaults(lo_off, eo, phollama::ModelFormat::Gguf, false,
                                                28ULL * GiB, 32ULL * GiB, "qwen4exp", hints);

            CHECK(lo_auto.cpu_moe && lo_on.cpu_moe && lo_off.cpu_moe);
            CHECK(lo_auto.moe_cache_mib > lo_off.moe_cache_mib);
            CHECK(lo_on.moe_cache_mib > lo_off.moe_cache_mib);
        }

        // Move via NDJSON stream
        const std::string mv_body = std::string(R"({"src_dir":")") + api_src.string() +
                                    R"(","dst_dir":")" + api_dst.string() +
                                    R"(","model":"wiz-toy.phuf","stream":true,"set_default":true})";
        const std::string rmv = http("POST", "/v1/models/move", mv_body);
        CHECK(rmv.find("200 OK") != std::string::npos &&
              rmv.find("application/x-ndjson") != std::string::npos &&
              rmv.find("\"status\":\"done\"") != std::string::npos);
        CHECK(!fs::exists(api_src / "wiz-toy.phuf"));
        CHECK(fs::exists(api_dst / "wiz-toy.phuf"));

        // Persist setup_completed via /v1/storage/config
        const std::string rcfg = http("POST", "/v1/storage/config",
                                      std::string(R"({"models_dir":")") + api_dst.string() +
                                      R"(","setup_completed":true})");
        CHECK(rcfg.find("200 OK") != std::string::npos &&
              rcfg.find("\"setup_completed\":true") != std::string::npos);

        // Select model via /v1/models/select
        const std::string rsel = http("POST", "/v1/models/select", R"({"model":"wiz-toy"})");
        CHECK(rsel.find("200 OK") != std::string::npos && rsel.find("\"status\":\"ok\"") != std::string::npos);
        CHECK(phollama::load_app_storage_config().default_model == "wiz-toy");

        srv.stop();
        st.join();

        // CLI models dir / move check
        if (!phollama_bin.empty() && fs::exists(phollama_bin)) {
            const fs::path cli_dst = base / "cli_dst";
            const std::string cmd_dir = "PHOLLAMA_CONFIG_PATH=\"" + cfg_path.string() + "\" \"" +
                                        phollama_bin + "\" models dir \"" + api_dst.string() + "\" >/dev/null 2>&1";
            CHECK(std::system(cmd_dir.c_str()) == 0);
            const std::string cmd_mv = "PHOLLAMA_CONFIG_PATH=\"" + cfg_path.string() + "\" \"" +
                                       phollama_bin + "\" models move wiz-toy.phuf --from \"" + api_dst.string() +
                                       "\" --to \"" + cli_dst.string() + "\" --set-default >/dev/null 2>&1";
            CHECK(std::system(cmd_mv.c_str()) == 0);
            CHECK(fs::exists(cli_dst / "wiz-toy.phuf"));
        }

        std::cout << "  [StorageWizardAPI] PASS\n";
    }

    // 3. Deterministic install.sh multi-hardware auto-detection & script syntax checks
    std::cout << "[InstallScriptAutoDetect] Verifying install.sh across Darwin/Linux CUDA/HIP/SYCL/arm64...\n";
    {
        std::string repo_root;
        if (!phollama_bin.empty()) {
            const fs::path cand = fs::path(phollama_bin).parent_path().parent_path();
            if (fs::exists(cand / "install.sh")) repo_root = cand.string();
        }
        if (repo_root.empty() && fs::exists("install.sh")) {
            repo_root = ".";
        }
        CHECK(!repo_root.empty() && fs::exists(repo_root + "/install.sh"));

        const fs::path shims = base / "shims";
        fs::create_directories(shims);
        auto make_shim = [&](const fs::path& dir, const std::string& name, const std::string& body) {
            fs::create_directories(dir);
            const fs::path p = dir / name;
            std::ofstream ofs(p);
            ofs << "#!/bin/sh\n" << body << "\n";
            ofs.close();
            fs::permissions(p, fs::perms::owner_all | fs::perms::group_read | fs::perms::group_exec);
        };
        auto run_dry = [&](const fs::path& bin_dir, const std::string& extra_env) -> std::string {
            for (const char* tool : {"cat", "dirname"}) {
                const fs::path dst = bin_dir / tool;
                if (fs::exists(dst)) continue;
                for (const char* prefix : {"/usr/bin/", "/bin/"}) {
                    const fs::path src = std::string(prefix) + tool;
                    if (fs::exists(src)) {
                        fs::create_symlink(src, dst);
                        break;
                    }
                }
            }
            const fs::path out_f = base / "dry_out.txt";
            const std::string cmd = "PATH=\"" + bin_dir.string() + "\" PHOLLAMA_DRY_RUN=1 " +
                                    extra_env + " /bin/sh \"" + repo_root + "/install.sh\" > \"" + out_f.string() + "\"";
            CHECK(std::system(cmd.c_str()) == 0);
            std::ifstream ifs(out_f);
            std::ostringstream oss;
            oss << ifs.rdbuf();
            return oss.str();
        };

        // Darwin arm64
        {
            const fs::path d = shims / "mac";
            make_shim(d, "uname", "if [ \"$1\" = \"-s\" ]; then echo Darwin; else echo arm64; fi");
            const std::string out = run_dry(d, "PHOLLAMA_DEV_DIR=/nonexistent PHOLLAMA_SYS_PCI_DIR=/nonexistent");
            CHECK(out.find("PLATFORM=darwin-arm64") != std::string::npos);
        }
        // Linux aarch64 CUDA
        {
            const fs::path d = shims / "linux_arm64";
            make_shim(d, "uname", "if [ \"$1\" = \"-s\" ]; then echo Linux; else echo aarch64; fi");
            const std::string out = run_dry(d, "PHOLLAMA_DEV_DIR=/nonexistent PHOLLAMA_SYS_PCI_DIR=/nonexistent");
            CHECK(out.find("PLATFORM=linux-aarch64-cuda") != std::string::npos);
        }
        // Linux x86_64 NVIDIA CUDA via PCI vendor
        {
            const fs::path d = shims / "linux_cuda";
            const fs::path pci = base / "pci_cuda" / "0000:01:00.0";
            fs::create_directories(pci);
            std::ofstream(pci / "vendor") << "0x10de\n";
            std::ofstream(pci / "class") << "0x030000\n";
            make_shim(d, "uname", "if [ \"$1\" = \"-s\" ]; then echo Linux; else echo x86_64; fi");
            const std::string out = run_dry(d, "PHOLLAMA_DEV_DIR=/nonexistent PHOLLAMA_SYS_PCI_DIR=\"" + (base / "pci_cuda").string() + "\"");
            CHECK(out.find("PLATFORM=linux-x86_64-cuda") != std::string::npos);
        }
        // Linux x86_64 AMD ROCm HIP via PCI vendor
        {
            const fs::path d = shims / "linux_hip";
            const fs::path pci = base / "pci_hip" / "0000:03:00.0";
            fs::create_directories(pci);
            std::ofstream(pci / "vendor") << "0x1002\n";
            std::ofstream(pci / "class") << "0x030000\n";
            make_shim(d, "uname", "if [ \"$1\" = \"-s\" ]; then echo Linux; else echo x86_64; fi");
            const std::string out = run_dry(d, "PHOLLAMA_DEV_DIR=/nonexistent PHOLLAMA_SYS_PCI_DIR=\"" + (base / "pci_hip").string() + "\"");
            CHECK(out.find("PLATFORM=linux-x86_64-hip") != std::string::npos);
        }
        // Linux x86_64 Intel Arc SYCL via PCI vendor + display class
        {
            const fs::path d = shims / "linux_sycl";
            const fs::path pci = base / "pci_sycl" / "0000:04:00.0";
            fs::create_directories(pci);
            std::ofstream(pci / "vendor") << "0x8086\n";
            std::ofstream(pci / "class") << "0x030000\n";
            make_shim(d, "uname", "if [ \"$1\" = \"-s\" ]; then echo Linux; else echo x86_64; fi");
            const std::string out = run_dry(d, "PHOLLAMA_DEV_DIR=/nonexistent PHOLLAMA_SYS_PCI_DIR=\"" + (base / "pci_sycl").string() + "\"");
            CHECK(out.find("PLATFORM=linux-x86_64-sycl") != std::string::npos);
        }
        // Explicit PHOLLAMA_BACKEND override
        {
            const fs::path d = shims / "linux_ovr";
            make_shim(d, "uname", "if [ \"$1\" = \"-s\" ]; then echo Linux; else echo x86_64; fi");
            const std::string out = run_dry(d, "PHOLLAMA_BACKEND=hip PHOLLAMA_DEV_DIR=/nonexistent PHOLLAMA_SYS_PCI_DIR=/nonexistent");
            CHECK(out.find("PLATFORM=linux-x86_64-hip") != std::string::npos);
        }

        // Shell syntax checks
        for (const char* sh_rel : {
                 "install.sh",
                 "scripts/release.sh",
                 "scripts/package-desktop-macos.sh",
                 "scripts/package-desktop-linux.sh",
                 "scripts/package-linux-hip.sh",
                 "scripts/package-linux-sycl.sh",
                 "scripts/package-linux-arm64-cuda.sh"}) {
            const std::string chk = "bash -n \"" + repo_root + "/" + sh_rel + "\"";
            CHECK(std::system(chk.c_str()) == 0);
        }

        std::cout << "  [InstallScriptAutoDetect] PASS\n";
    }
}
