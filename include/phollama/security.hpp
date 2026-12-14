#pragma once

#include "phollama/telemetry.hpp"

#include <cstdint>
#include <string>

namespace phollama {

// Cryptographically strong random API key formatted as "phk_<32 lowercase hex chars>".
std::string generate_api_key();

// Timing-invariant byte comparison to prevent API key timing side channels.
bool constant_time_equals(const std::string& a, const std::string& b);

// True if host represents loopback (127.0.0.1, localhost, ::1, [::1]).
bool is_loopback_host(const std::string& host);

// DNS-rebinding defense for unauthenticated HTTP requests.
bool is_allowed_host_header(const std::string& host_header,
                            const std::string& bound_host,
                            uint16_t bound_port);

// Strict opt-in CORS header resolution (empty allowed_cors_origin disables CORS).
std::string sanitize_cors_origin(const std::string& request_origin,
                                 const std::string& allowed_cors_origin);

// Prometheus text exposition format (0.0.4) for GET /metrics.
std::string format_prometheus_metrics(const ServerTelemetrySnapshot& snap);

} // namespace phollama
