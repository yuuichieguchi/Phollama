    // ------------------------------------------------------------------
    // Remote SSH (1A/2A/4B) & Detached Session Runner (3A) Tests
    // ------------------------------------------------------------------
    {
        using namespace phollama;

        // R3: Strict validation & SSH option-injection rejection
        {
            RemoteHostConfig ok_cfg;
            ok_cfg.name = "gpu-box";
            ok_cfg.host = "192.168.1.50";
            ok_cfg.user = "alice";
            ok_cfg.ssh_port = 2222;
            ok_cfg.remote_port = 11435;
            std::string err;
            CHECK(validate_remote_host_config(ok_cfg, err));

            // Leading dash injection attempts must be rejected
            RemoteHostConfig bad_host = ok_cfg;
            bad_host.host = "-oProxyCommand=id";
            CHECK(!validate_remote_host_config(bad_host, err));

            RemoteHostConfig bad_user = ok_cfg;
            bad_user.user = "-lroot";
            CHECK(!validate_remote_host_config(bad_user, err));

            RemoteHostConfig bad_name = ok_cfg;
            bad_name.name = "-rf";
            CHECK(!validate_remote_host_config(bad_name, err));

            RemoteHostConfig reserved = ok_cfg;
            reserved.name = "local";
            CHECK(!validate_remote_host_config(reserved, err));

            RemoteHostConfig parsed;
            CHECK(parse_remote_spec("ssh://bob@my-server.local:2202", parsed, err));
            CHECK(parsed.user == "bob");
            CHECK(parsed.host == "my-server.local");
            CHECK(parsed.ssh_port == 2202);

            CHECK(parse_remote_spec("alice@[::1]:2222", parsed, err));
            CHECK(parsed.user == "alice");
            CHECK(parsed.host == "::1");
            CHECK(parsed.ssh_port == 2222);

            CHECK(!parse_remote_spec("-oProxyCommand=evil", parsed, err));
            CHECK(!parse_remote_spec("user@host;rm -rf /", parsed, err));
        }

        // Cross-OS bootstrap & daemon command generation (4B)
        {
            auto posix_boot = build_posix_bootstrap_script("0.17.0");
            CHECK(posix_boot.find("linux-x86_64-") != std::string::npos);
            CHECK(posix_boot.find("darwin-arm64") != std::string::npos);
            CHECK(posix_boot.find("sha256sum") != std::string::npos);
            CHECK(posix_boot.find("$HOME/.phollama/bin") != std::string::npos);

            auto win_boot = build_windows_bootstrap_script("0.17.0");
            CHECK(win_boot.find("phollama-windows-x86_64.zip") != std::string::npos);
            CHECK(win_boot.find("Get-FileHash") != std::string::npos);
            CHECK(win_boot.find("LOCALAPPDATA") != std::string::npos);

            RemoteHostConfig wcfg;
            wcfg.name = "winbox";
            wcfg.host = "win.local";
            wcfg.remote_port = 11435;
            wcfg.remote_workdir = "C:\\Users\\dev\\proj";
            auto win_start = build_windows_daemon_start_cmd(wcfg, "C:\\Users\\dev\\AppData\\Local\\Phollama\\bin\\Phollama.exe");
            CHECK(win_start.find("powershell") != std::string::npos);
            CHECK(win_start.find("serve --daemon") != std::string::npos);

            auto wcmdline = build_windows_daemon_cmdline({
                "C:\\Program Files\\Phollama\\Phollama.exe", "serve", "--daemon", "--tui", "--port", "11435"
            });
            CHECK(wcmdline.find("--daemon-child") != std::string::npos);
            CHECK(wcmdline.find(" --daemon ") == std::string::npos);
            CHECK(wcmdline.find("--tui") == std::string::npos);
            CHECK(wcmdline.find("\"C:\\Program Files\\Phollama\\Phollama.exe\"") != std::string::npos);

            auto ssh_args = build_ssh_base_args(wcfg, true, "/tmp/cm-test");
            auto sep_it = std::find(ssh_args.begin(), ssh_args.end(), "--");
            CHECK(sep_it != ssh_args.end());
            CHECK((sep_it + 1) != ssh_args.end() && *(sep_it + 1) == "win.local");
        }

        // Mock SSH binary tests for Windows probe (2A/4B)
        {
            std::string mock_win = tmp_dir + "/mock_ssh_win.sh";
            {
                std::ofstream ofs(mock_win);
                ofs << "#!/bin/sh\n"
                    << "cmd=\"\"\nfor a in \"$@\"; do cmd=\"$a\"; done\n"
                    << "case \"$cmd\" in\n"
                    << "  *uname*) exit 1 ;;\n"
                    << "  *WINDOWS_NT*) echo WINDOWS_NT; echo X64; exit 0 ;;\n"
                    << "  *BIN=*) echo 'BIN=C:\\Users\\dev\\AppData\\Local\\Phollama\\bin\\Phollama.exe'; echo 'Phollama v0.17.0 (abc)'; exit 0 ;;\n"
                    << "  *) exit 0 ;;\n"
                    << "esac\n";
            }
            ::chmod(mock_win.c_str(), 0755);
            const char* old_ssh = std::getenv("PHOLLAMA_SSH_BIN");
            std::string saved_ssh = old_ssh ? old_ssh : "";
            ::setenv("PHOLLAMA_SSH_BIN", mock_win.c_str(), 1);
            RemoteHostConfig h;
            h.name = "win-mock";
            h.host = "win.example";
            auto probe = probe_remote_host(h, true);
            CHECK(probe.ok);
            CHECK(probe.os == "windows");
            CHECK(probe.arch == "x86_64");
            CHECK(probe.version == "0.17.0");
            CHECK(probe.binary_path.find("Phollama.exe") != std::string::npos);
            if (old_ssh) ::setenv("PHOLLAMA_SSH_BIN", saved_ssh.c_str(), 1);
            else ::unsetenv("PHOLLAMA_SSH_BIN");
        }

        // Detached SessionRunManager + HttpServer /v1/sessions/<id>/runs & /events (I1, I2, I3, I4)
        {
            std::string sess_phuf = tmp_dir + "/sess_toy.phuf";
            phollama::create_toy_phuf_model(sess_phuf, phollama::DType::F32, 9191);
            ModelRegistry reg;
            reg.register_model(sess_phuf, "toy");
            ServerConfig scfg;
            scfg.sessions_dir = tmp_dir + "/sessions_remote_test";
            HttpServer srv(reg, scfg);

            // Start a detached run via HTTP socketpair
            std::string start_body = R"({"model":"toy","max_tokens":12,"append_user_message":{"role":"user","content":"hello"}})";
            std::string start_req =
                "POST /v1/sessions/sess_test_detached/runs HTTP/1.1\r\n"
                "Host: 127.0.0.1\r\nContent-Type: application/json\r\n"
                "Content-Length: " + std::to_string(start_body.size()) + "\r\nConnection: close\r\n\r\n" + start_body;
            std::string start_resp = http_request_socketpair(srv, start_req);
            CHECK(start_resp.find("200 OK") != std::string::npos);
            size_t bpos = start_resp.find("\r\n\r\n");
            CHECK(bpos != std::string::npos);
            auto sj = JsonValue::parse(start_resp.substr(bpos + 4));
            std::string run_id = sj.at_or_null("run_id").as_string();
            CHECK(!run_id.empty());

            // Stream /events with after_seq=0 (receives snapshot + run_finished + [DONE])
            std::string ev_req =
                "GET /v1/sessions/sess_test_detached/events?after_seq=0&run_id=" + run_id +
                " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
            std::string ev_resp = http_request_socketpair(srv, ev_req);
            CHECK(ev_resp.find("200 OK") != std::string::npos);
            CHECK(ev_resp.find("\"type\":\"snapshot\"") != std::string::npos ||
                  ev_resp.find("\"type\": \"snapshot\"") != std::string::npos);
            CHECK(ev_resp.find("\"type\":\"run_finished\"") != std::string::npos ||
                  ev_resp.find("\"type\": \"run_finished\"") != std::string::npos);
            CHECK(ev_resp.find("data: [DONE]") != std::string::npos);

            // Verify persisted SessionRecord has user + completed assistant message (I4)
            std::string get_resp = http_request_socketpair(
                srv, "GET /v1/sessions/sess_test_detached HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
            CHECK(get_resp.find("200 OK") != std::string::npos);
            size_t gb = get_resp.find("\r\n\r\n");
            CHECK(gb != std::string::npos);
            auto gj = JsonValue::parse(get_resp.substr(gb + 4));
            CHECK(gj.at_or_null("messages").is_array());
            CHECK(gj.at_or_null("messages").as_array().size() >= 2);
            CHECK(gj.at_or_null("messages").as_array().back().at_or_null("role").as_string() == "assistant");

            // Check /v1/daemon/shutdown is forbidden on non-daemon server
            std::string sd_resp = http_request_socketpair(
                srv, "POST /v1/daemon/shutdown HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
            CHECK(sd_resp.find("403 Forbidden") != std::string::npos);

            // Check /v1/remotes control plane CRUD
            const char* old_rcfg = std::getenv("PHOLLAMA_REMOTES_CONFIG");
            std::string saved_rcfg = old_rcfg ? old_rcfg : "";
            std::string tmp_rcfg = tmp_dir + "/remotes_test.json";
            ::setenv("PHOLLAMA_REMOTES_CONFIG", tmp_rcfg.c_str(), 1);

            std::string add_body = R"({"name":"testbox","host":"127.0.0.1","user":"alice","remote_port":11435})";
            std::string add_resp = http_request_socketpair(
                srv, "POST /v1/remotes HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
                         std::to_string(add_body.size()) + "\r\nConnection: close\r\n\r\n" + add_body);
            CHECK(add_resp.find("200 OK") != std::string::npos);
            CHECK(add_resp.find("testbox") != std::string::npos);

            // Reject invalid option-injection host via HTTP API
            std::string bad_body = R"({"name":"evil","host":"-oProxyCommand=id"})";
            std::string bad_resp = http_request_socketpair(
                srv, "POST /v1/remotes HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
                         std::to_string(bad_body.size()) + "\r\nConnection: close\r\n\r\n" + bad_body);
            CHECK(bad_resp.find("400 Bad Request") != std::string::npos);

            // Delete testbox
            std::string del_resp = http_request_socketpair(
                srv, "DELETE /v1/remotes/testbox HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
            CHECK(del_resp.find("200 OK") != std::string::npos);

            if (old_rcfg) ::setenv("PHOLLAMA_REMOTES_CONFIG", saved_rcfg.c_str(), 1);
            else ::unsetenv("PHOLLAMA_REMOTES_CONFIG");
        }

        // I1 (409 Conflict), I2 (disconnect non-cancellation), Approval pause-resume
        {
            struct SlowToolMockEngine final : public InferenceEngine {
                ModelMetadata meta;
                std::atomic<int> calls{0};
                SlowToolMockEngine() {
                    meta.model_name = "mock-approval";
                    meta.architecture = "mock";
                    meta.max_context_tokens = 2048;
                }
                const ModelMetadata& metadata() const override { return meta; }
                std::vector<uint32_t> tokenize(std::string_view text, bool) const override {
                    return std::vector<uint32_t>(std::max<size_t>(1, text.size() / 4), 1u);
                }
                std::string detokenize(const std::vector<uint32_t>& ids, bool) const override {
                    return std::string(ids.size(), 'a');
                }
                std::string format_chat(const std::vector<ChatMessage>&, const JsonArray&, bool) const override {
                    return "prompt";
                }
                ParsedAssistantReply parse_assistant_output(std::string_view raw) const override {
                    ParsedAssistantReply r;
                    if (raw.find("MOCK_TOOL_CALL") != std::string_view::npos) {
                        JsonObject fn;
                        fn["name"] = "write_file";
                        fn["arguments"] = R"({"path":"hello.txt","content":"hi"})";
                        JsonObject tc;
                        tc["id"] = "call_mock_1";
                        tc["type"] = "function";
                        tc["function"] = JsonValue(std::move(fn));
                        r.tool_calls.emplace_back(std::move(tc));
                    } else {
                        r.content = std::string(raw);
                    }
                    return r;
                }
                std::vector<std::string> default_stop_sequences() const override { return {}; }
                GenerationResult generate(
                    const std::vector<uint32_t>&,
                    const SamplingParams& params,
                    const std::function<bool(uint32_t, std::string_view)>& on_token) const override {
                    int n = const_cast<std::atomic<int>&>(calls).fetch_add(1);
                    GenerationResult res;
                    if (n == 0) {
                        // Emit a tool call on step 0
                        res.text = "MOCK_TOOL_CALL";
                        res.finish_reason = "tool_calls";
                    } else {
                        std::string out = "final answer after tool";
                        for (size_t i = 0; i < out.size(); ++i) {
                            if (params.cancel_flag && params.cancel_flag->load(std::memory_order_acquire)) {
                                res.finish_reason = "cancelled";
                                return res;
                            }
                            if (on_token) on_token(1u, std::string_view(out.data() + i, 1));
                            std::this_thread::sleep_for(std::chrono::milliseconds(5));
                        }
                        res.text = out;
                        res.finish_reason = "stop";
                    }
                    res.stats.completion_tokens = res.text.size();
                    return res;
                }
                std::string inspect_report() const override { return "mock"; }
            };

            std::string ws_dir = tmp_dir + "/ws_approval_test";
            std::filesystem::create_directories(ws_dir);
            ModelRegistry mreg;
            auto mock_eng = std::make_shared<SlowToolMockEngine>();
            mreg.register_external_engine(mock_eng, "mock-approval", true);

            ServerConfig scfg;
            scfg.sessions_dir = tmp_dir + "/sessions_approval_test";
            scfg.enable_local_tools = true;
            scfg.tools_workdir = ws_dir;
            HttpServer srv(mreg, scfg);

            // Start run requiring approval for write_file
            std::string body = R"({"model":"mock-approval","tools_enabled":true,"enabled_tools":["write_file"],"tool_policies":{"write_file":"ask"},"append_user_message":{"role":"user","content":"create file"}})";
            std::string r1 = http_request_socketpair(
                srv, "POST /v1/sessions/sess_app/runs HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
                         std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body);
            CHECK(r1.find("200 OK") != std::string::npos);

            // Wait until run pauses at waiting_approval
            bool saw_waiting = false;
            for (int i = 0; i < 60; ++i) {
                std::string gr = http_request_socketpair(
                    srv, "GET /v1/sessions/sess_app HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
                if (gr.find("waiting_approval") != std::string::npos) {
                    saw_waiting = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            CHECK(saw_waiting);

            // I1: Concurrent start on the same session must return 409 Conflict with active_run
            std::string r_dup = http_request_socketpair(
                srv, "POST /v1/sessions/sess_app/runs HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
                         std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body);
            CHECK(r_dup.find("409 Conflict") != std::string::npos);
            CHECK(r_dup.find("active_run") != std::string::npos);

            // I2: Closing an SSE subscriber while waiting_approval must NOT cancel the run
            {
                int sv[2] = {-1, -1};
                CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
                std::thread t_srv([&srv, fd = sv[0]]() {
                    srv.serve_stream(fd, fd, false);
                    ::close(fd);
                });
                std::string ev_req = "GET /v1/sessions/sess_app/events?after_seq=0 HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
                (void)::write(sv[1], ev_req.data(), ev_req.size());
                char buf[2048];
                (void)::read(sv[1], buf, sizeof(buf));
                ::close(sv[1]); // Abrupt client disconnect!
                t_srv.join();

                // Verify still waiting_approval (NOT cancelled!)
                std::string gr2 = http_request_socketpair(
                    srv, "GET /v1/sessions/sess_app HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
                CHECK(gr2.find("waiting_approval") != std::string::npos);
            }

            // Approve the pending tool call -> run completes & writes file!
            std::string app_body = R"({"tool_call_id":"call_mock_1","approved":true})";
            std::string r_app = http_request_socketpair(
                srv, "POST /v1/sessions/sess_app/runs/approve HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
                         std::to_string(app_body.size()) + "\r\nConnection: close\r\n\r\n" + app_body);
            CHECK(r_app.find("200 OK") != std::string::npos);

            // Wait for completion and verify file + persisted final answer
            bool completed = false;
            for (int i = 0; i < 60; ++i) {
                std::string gr = http_request_socketpair(
                    srv, "GET /v1/sessions/sess_app HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
                if (gr.find("final answer after tool") != std::string::npos &&
                    gr.find("\"active_run\":null") != std::string::npos) {
                    completed = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            CHECK(completed);
            CHECK(std::filesystem::exists(ws_dir + "/hello.txt"));
        }

        // R1 / R2: End-to-end Proxy + Remote Daemon Survival test via isolated daemon & mock SSH forwarder
        if (argc >= 2 && argv[1] && argv[1][0] != '\0') {
            std::string phollama_bin = argv[1];
            std::string d_phuf = tmp_dir + "/daemon_r1.phuf";
            phollama::create_toy_phuf_model(d_phuf, phollama::DType::F32, 4242);
            std::string d_state = tmp_dir + "/r1_daemon.json";
            std::string d_log = tmp_dir + "/r1_daemon.log";
            std::string r_cfg = tmp_dir + "/r1_remotes.json";
            std::string mock_ssh = tmp_dir + "/mock_ssh_fwd.py";
            {
                std::ofstream ofs(mock_ssh);
                ofs << "#!/usr/bin/env python3\n"
                    << "import os, socket, subprocess, sys, threading\n"
                    << "args = sys.argv[1:]\n"
                    << "if '-O' in args: sys.exit(0)\n"
                    << "if '-L' in args:\n"
                    << "    idx = args.index('-L')\n"
                    << "    lp_s, rp_s = args[idx+1].split(':')[1], args[idx+1].split(':')[3]\n"
                    << "    lp, rp = int(lp_s), int(rp_s)\n"
                    << "    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
                    << "    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
                    << "    srv.bind(('127.0.0.1', lp)); srv.listen(16)\n"
                    << "    def pipe(a, b, close_both=False):\n"
                    << "        try:\n"
                    << "            while True:\n"
                    << "                d = a.recv(4096)\n"
                    << "                if not d: break\n"
                    << "                b.sendall(d)\n"
                    << "        except Exception: pass\n"
                    << "        finally:\n"
                    << "            try: b.shutdown(socket.SHUT_RDWR if close_both else socket.SHUT_WR)\n"
                    << "            except Exception: pass\n"
                    << "            if close_both:\n"
                    << "                try: a.shutdown(socket.SHUT_RDWR)\n"
                    << "                except Exception: pass\n"
                    << "                try: a.close()\n"
                    << "                except Exception: pass\n"
                    << "                try: b.close()\n"
                    << "                except Exception: pass\n"
                    << "    while True:\n"
                    << "        c, _ = srv.accept()\n"
                    << "        try:\n"
                    << "            u = socket.create_connection(('127.0.0.1', rp))\n"
                    << "        except Exception:\n"
                    << "            c.close()\n"
                    << "            continue\n"
                    << "        threading.Thread(target=pipe, args=(c, u, False), daemon=True).start()\n"
                    << "        threading.Thread(target=pipe, args=(u, c, True), daemon=True).start()\n"
                    << "cmd = args[-1]\n"
                    << "if 'uname' in cmd:\n"
                    << "    print('Darwin'); print('arm64'); sys.exit(0)\n"
                    << "if 'BIN=' in cmd:\n"
                    << "    print('BIN=' + os.environ['PHOLLAMA_TEST_BIN'])\n"
                    << "    print('Phollama v' + os.environ.get('PHOLLAMA_TEST_VER', '0.17.0') + ' (test)')\n"
                    << "    sys.exit(0)\n"
                    << "if 'status --json' in cmd:\n"
                    << "    r = subprocess.run([os.environ['PHOLLAMA_TEST_BIN'], 'status', '--json', '--include-auth'], capture_output=True, text=True)\n"
                    << "    sys.stdout.write(r.stdout); sys.exit(r.returncode)\n"
                    << "sys.exit(0)\n";
            }
            ::chmod(mock_ssh.c_str(), 0755);

            // Start isolated real Phollama daemon
            const char* old_ds = std::getenv("PHOLLAMA_DAEMON_STATE");
            std::string saved_ds = old_ds ? old_ds : "";
            const char* old_rc = std::getenv("PHOLLAMA_REMOTES_CONFIG");
            std::string saved_rc = old_rc ? old_rc : "";
            const char* old_ssh = std::getenv("PHOLLAMA_SSH_BIN");
            std::string saved_ssh = old_ssh ? old_ssh : "";
            const char* old_tb = std::getenv("PHOLLAMA_TEST_BIN");
            std::string saved_tb = old_tb ? old_tb : "";
            const char* old_tv = std::getenv("PHOLLAMA_TEST_VER");
            std::string saved_tv = old_tv ? old_tv : "";

            ::setenv("PHOLLAMA_DAEMON_STATE", d_state.c_str(), 1);
            ::setenv("PHOLLAMA_REMOTES_CONFIG", r_cfg.c_str(), 1);
            ::setenv("PHOLLAMA_SSH_BIN", mock_ssh.c_str(), 1);
            ::setenv("PHOLLAMA_TEST_BIN", phollama_bin.c_str(), 1);
            ::setenv("PHOLLAMA_TEST_VER", phollama::version_string().data(), 1);

            std::string start_cmd = "\"" + phollama_bin + "\" serve \"" + d_phuf +
                                    "\" --host 127.0.0.1 --port 0 --daemon --log-file \"" + d_log + "\"";
            CHECK(std::system(start_cmd.c_str()) == 0);

            DaemonState dst;
            CHECK(read_daemon_state(dst));
            CHECK(dst.pid > 0 && dst.port > 0);
            CHECK(is_process_alive(dst.pid));

            {
                ModelRegistry local_reg;
                ServerConfig lcfg;
                lcfg.sessions_dir = tmp_dir + "/r1_local_sess";
                HttpServer client_srv(local_reg, lcfg);

                std::string add_b = R"({"name":"r1host","host":"127.0.0.1","remote_port":)" + std::to_string(dst.port) + "}";
                std::string add_r = http_request_socketpair(
                    client_srv, "POST /v1/remotes HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
                                    std::to_string(add_b.size()) + "\r\nConnection: close\r\n\r\n" + add_b);
                CHECK(add_r.find("200 OK") != std::string::npos);

                std::string sel_b = R"({"target":"r1host","auto_bootstrap":false})";
                std::string sel_r = http_request_socketpair(
                    client_srv, "POST /v1/remotes/select HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
                                    std::to_string(sel_b.size()) + "\r\nConnection: close\r\n\r\n" + sel_b);
                CHECK(sel_r.find("200 OK") != std::string::npos);

                bool connected = false;
                for (int i = 0; i < 60; ++i) {
                    std::string st_r = http_request_socketpair(
                        client_srv, "GET /v1/remotes HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
                    if (st_r.find("\"state\":\"connected\"") != std::string::npos ||
                        st_r.find("\"state\": \"connected\"") != std::string::npos) {
                        connected = true;
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                }
                CHECK(connected);

                // Verify transparent proxy reaches remote daemon's /v1/models
                std::string proxied_models = http_request_socketpair(
                    client_srv, "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
                CHECK(proxied_models.find("200 OK") != std::string::npos);
                CHECK(proxied_models.find("\"data\"") != std::string::npos);
                CHECK(proxied_models.find("Phollama") != std::string::npos);

                // Verify proxied detached session run executes on remote daemon
                std::string prun_body = R"({"max_tokens":6,"append_user_message":{"role":"user","content":"proxy hello"}})";
                std::string prun_r = http_request_socketpair(
                    client_srv, "POST /v1/sessions/sess_proxy_r1/runs HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
                                    std::to_string(prun_body.size()) + "\r\nConnection: close\r\n\r\n" + prun_body);
                CHECK(prun_r.find("200 OK") != std::string::npos);
                CHECK(prun_r.find("run_id") != std::string::npos);

                // Destroy client_srv (simulates client closing/exiting)
            }

            // R1: Remote daemon MUST still be alive and healthy after client_srv destruction!
            CHECK(is_process_alive(dst.pid));
            std::string stop_cmd = "\"" + phollama_bin + "\" stop";
            CHECK(std::system(stop_cmd.c_str()) == 0);
            CHECK(!is_process_alive(dst.pid));

            if (old_ds) ::setenv("PHOLLAMA_DAEMON_STATE", saved_ds.c_str(), 1);
            else ::unsetenv("PHOLLAMA_DAEMON_STATE");
            if (old_rc) ::setenv("PHOLLAMA_REMOTES_CONFIG", saved_rc.c_str(), 1);
            else ::unsetenv("PHOLLAMA_REMOTES_CONFIG");
            if (old_ssh) ::setenv("PHOLLAMA_SSH_BIN", saved_ssh.c_str(), 1);
            else ::unsetenv("PHOLLAMA_SSH_BIN");
            if (old_tb) ::setenv("PHOLLAMA_TEST_BIN", saved_tb.c_str(), 1);
            else ::unsetenv("PHOLLAMA_TEST_BIN");
            if (old_tv) ::setenv("PHOLLAMA_TEST_VER", saved_tv.c_str(), 1);
            else ::unsetenv("PHOLLAMA_TEST_VER");
        }

        // WebUI HTML includes remote switcher & detached run handlers
        {
            const std::string& html = phollama::webui_index_html();
            CHECK(html.find("id=\"remoteBtn\"") != std::string::npos);
            CHECK(html.find("id=\"remoteModal\"") != std::string::npos);
            CHECK(html.find("attachToSessionRun") != std::string::npos);
            CHECK(html.find("/v1/remotes/select") != std::string::npos);
            CHECK(html.find("/v1/sessions/' + encodeURIComponent(sid) + '/runs") != std::string::npos);
            CHECK(html.find("saveThreadsLocal") != std::string::npos);
            CHECK(html.find("hydrateGeneration") != std::string::npos);
            CHECK(html.find("threadMutationSeq") != std::string::npos);
            const size_t ensure_pos = html.find("async function ensureThreadLoaded(");
            const size_t hydrate_pos = html.find("async function hydrateServerSessions(");
            CHECK(ensure_pos != std::string::npos && hydrate_pos != std::string::npos && hydrate_pos > ensure_pos);
            const std::string ensure_body = html.substr(ensure_pos, hydrate_pos - ensure_pos);
            CHECK(ensure_body.find("saveThreadsLocal()") != std::string::npos);
            CHECK(ensure_body.find("saveThreads()") == std::string::npos);
            const size_t load_pos = html.find("function loadThreads()");
            const size_t ser_pos = html.find("function serializeSessionMessages(");
            CHECK(load_pos != std::string::npos && ser_pos != std::string::npos && ser_pos > load_pos);
            const std::string load_body = html.substr(load_pos, ser_pos - load_pos);
            CHECK(load_body.find("hydrateServerSessions(gen)") != std::string::npos);
            CHECK(load_body.find("createThread") == std::string::npos);
        }

        std::cout << "  [RemoteSessions] PASS\n";
    }
