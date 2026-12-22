#pragma once
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <chrono>
#include <mutex>
#include <sstream>
#include <algorithm>
#include "engine_base.hpp"

namespace yoke {

// Minimal self-contained JSON helpers for OpenAI-compatible HTTP API (0 external deps!)
namespace json {

inline std::string escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

inline void skip_ws(const std::string& s, size_t& p) {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p;
}

inline bool parse_string(const std::string& s, size_t& p, std::string& out) {
    skip_ws(s, p);
    if (p >= s.size() || s[p] != '"') return false;
    ++p;
    out.clear();
    while (p < s.size()) {
        char c = s[p++];
        if (c == '"') return true;
        if (c == '\\' && p < s.size()) {
            char e = s[p++];
            switch (e) {
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u':
                    if (p + 4 <= s.size()) {
                        uint32_t cp = (uint32_t)std::strtoul(s.substr(p, 4).c_str(), nullptr, 16);
                        p += 4;
                        out += Tokenizer::cp_to_utf8(cp);
                    }
                    break;
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

// Find a top-level (or nested within object range [beg, end)) key's value start index
inline bool find_key_value(const std::string& s, size_t beg, size_t end, const std::string& key, size_t& val_pos) {
    size_t p = beg;
    skip_ws(s, p);
    if (p >= end || s[p] != '{') return false;
    ++p;
    int depth = 0;
    while (p < end) {
        skip_ws(s, p);
        if (p >= end || s[p] == '}') return false;
        if (s[p] == ',') { ++p; continue; }
        std::string k;
        if (!parse_string(s, p, k)) return false;
        skip_ws(s, p);
        if (p >= end || s[p] != ':') return false;
        ++p;
        skip_ws(s, p);
        if (k == key && depth == 0) {
            val_pos = p;
            return true;
        }
        // Skip value
        if (p >= end) return false;
        if (s[p] == '"') {
            std::string dummy;
            if (!parse_string(s, p, dummy)) return false;
        } else if (s[p] == '{' || s[p] == '[') {
            char open = s[p], close = (open == '{') ? '}' : ']';
            int d = 1;
            ++p;
            while (p < end && d > 0) {
                if (s[p] == '"') { std::string dummy; parse_string(s, p, dummy); continue; }
                if (s[p] == open) d++;
                else if (s[p] == close) d--;
                ++p;
            }
        } else {
            while (p < end && s[p] != ',' && s[p] != '}' && s[p] != ']') ++p;
        }
    }
    return false;
}

inline bool get_string(const std::string& s, size_t beg, size_t end, const std::string& key, std::string& out) {
    size_t vp = 0;
    if (!find_key_value(s, beg, end, key, vp)) return false;
    return parse_string(s, vp, out);
}

inline bool get_number(const std::string& s, size_t beg, size_t end, const std::string& key, double& out) {
    size_t vp = 0;
    if (!find_key_value(s, beg, end, key, vp)) return false;
    char* ep = nullptr;
    out = std::strtod(s.c_str() + vp, &ep);
    return ep != (s.c_str() + vp);
}

inline bool get_bool(const std::string& s, size_t beg, size_t end, const std::string& key, bool& out) {
    size_t vp = 0;
    if (!find_key_value(s, beg, end, key, vp)) return false;
    if (s.compare(vp, 4, "true") == 0)  { out = true;  return true; }
    if (s.compare(vp, 5, "false") == 0) { out = false; return true; }
    return false;
}

struct ChatMessage {
    std::string role;
    std::string content;
};

inline std::vector<ChatMessage> parse_messages(const std::string& s) {
    std::vector<ChatMessage> msgs;
    size_t vp = 0;
    if (!find_key_value(s, 0, s.size(), "messages", vp)) return msgs;
    skip_ws(s, vp);
    if (vp >= s.size() || s[vp] != '[') return msgs;
    ++vp;
    while (vp < s.size()) {
        skip_ws(s, vp);
        if (vp >= s.size() || s[vp] == ']') break;
        if (s[vp] == ',') { ++vp; continue; }
        if (s[vp] != '{') break;
        size_t obj_beg = vp;
        int d = 1;
        ++vp;
        while (vp < s.size() && d > 0) {
            if (s[vp] == '"') { std::string dummy; parse_string(s, vp, dummy); continue; }
            if (s[vp] == '{') d++;
            else if (s[vp] == '}') d--;
            ++vp;
        }
        size_t obj_end = vp;
        ChatMessage m;
        get_string(s, obj_beg, obj_end, "role", m.role);
        get_string(s, obj_beg, obj_end, "content", m.content);
        if (!m.role.empty() || !m.content.empty()) msgs.push_back(std::move(m));
    }
    return msgs;
}

inline std::vector<std::string> parse_stop(const std::string& s) {
    std::vector<std::string> stops;
    size_t vp = 0;
    if (!find_key_value(s, 0, s.size(), "stop", vp)) return stops;
    skip_ws(s, vp);
    if (vp >= s.size()) return stops;
    if (s[vp] == '"') {
        std::string one;
        if (parse_string(s, vp, one) && !one.empty()) stops.push_back(one);
    } else if (s[vp] == '[') {
        ++vp;
        while (vp < s.size()) {
            skip_ws(s, vp);
            if (vp >= s.size() || s[vp] == ']') break;
            if (s[vp] == ',') { ++vp; continue; }
            std::string item;
            if (!parse_string(s, vp, item)) break;
            if (!item.empty()) stops.push_back(item);
        }
    }
    return stops;
}

} // namespace json

class OpenAIServer {
public:
    EngineBase* eng = nullptr;
    std::mutex eng_mtx;
    uint64_t req_counter = 0;

    explicit OpenAIServer(EngineBase* engine) : eng(engine) {}

    std::string format_chat_prompt(const std::vector<json::ChatMessage>& msgs) const {
        const auto& cfg = eng->config();
        const auto& tok = eng->tokenizer();
        std::string out;
        if (cfg.arch == "gemma4") {
            bool has_g4_turn = (tok.token_to_id.count("<|turn>") > 0);
            std::string sot = has_g4_turn ? "<|turn>" : "<start_of_turn>";
            std::string eot = has_g4_turn ? "<turn|>" : "<end_of_turn>";
            for (const auto& m : msgs) {
                std::string role = (m.role == "assistant") ? "model" : m.role;
                out += sot + role + "\n" + m.content + eot + "\n";
            }
            out += sot + "model\n";
        } else {
            // Qwen3 / Qwen3.5 / Qwen3.6 ChatML format
            for (const auto& m : msgs) {
                out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
            }
            out += "<|im_start|>assistant\n";
        }
        return out;
    }

    static bool send_all(SOCKET sock, const char* data, size_t len) {
        size_t sent = 0;
        while (sent < len) {
            int r = ::send(sock, data + sent, (int)(len - sent), 0);
            if (r <= 0) return false;
            sent += (size_t)r;
        }
        return true;
    }

    static void send_json(SOCKET sock, int status_code, const char* status_text, const std::string& body) {
        std::ostringstream oss;
        oss << "HTTP/1.1 " << status_code << " " << status_text << "\r\n"
            << "Content-Type: application/json; charset=utf-8\r\n"
            << "Access-Control-Allow-Origin: *\r\n"
            << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            << "Content-Length: " << body.size() << "\r\n"
            << "Connection: close\r\n\r\n"
            << body;
        std::string resp = oss.str();
        send_all(sock, resp.data(), resp.size());
    }

    static bool read_http_request(SOCKET sock, std::string& method, std::string& path, std::string& body) {
        std::string raw;
        char buf[8192];
        size_t header_end = std::string::npos;
        size_t content_len = 0;

        while (true) {
            int n = ::recv(sock, buf, sizeof(buf), 0);
            if (n <= 0) break;
            raw.append(buf, (size_t)n);
            if (header_end == std::string::npos) {
                header_end = raw.find("\r\n\r\n");
                if (header_end != std::string::npos) {
                    std::string hdrs = raw.substr(0, header_end);
                    std::string low = hdrs;
                    std::transform(low.begin(), low.end(), low.begin(), [](unsigned char c) { return (char)std::tolower(c); });
                    size_t cl = low.find("content-length:");
                    if (cl != std::string::npos) {
                        content_len = (size_t)std::strtoull(low.c_str() + cl + 15, nullptr, 10);
                    }
                    if (raw.size() >= header_end + 4 + content_len) break;
                }
            } else {
                if (raw.size() >= header_end + 4 + content_len) break;
            }
            if (raw.size() > 16 * 1024 * 1024) break;
        }
        if (header_end == std::string::npos) return false;
        if (raw.size() < header_end + 4 + content_len) return false;

        size_t sp1 = raw.find(' ');
        size_t sp2 = (sp1 != std::string::npos) ? raw.find(' ', sp1 + 1) : std::string::npos;
        if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
        method = raw.substr(0, sp1);
        path   = raw.substr(sp1 + 1, sp2 - sp1 - 1);
        size_t qm = path.find('?');
        if (qm != std::string::npos) path.resize(qm);
        body = raw.substr(header_end + 4, content_len);
        return true;
    }

    void handle_generation(SOCKET sock, const std::string& body, bool is_chat) {
        bool headers_sent = false;
        try {
        std::string prompt;
        if (is_chat) {
            auto msgs = json::parse_messages(body);
            if (msgs.empty()) {
                send_json(sock, 400, "Bad Request", "{\"error\":{\"message\":\"Missing or empty messages\"}}");
                return;
            }
            prompt = format_chat_prompt(msgs);
        } else {
            if (!json::get_string(body, 0, body.size(), "prompt", prompt)) {
                send_json(sock, 400, "Bad Request", "{\"error\":{\"message\":\"Missing prompt\"}}");
                return;
            }
        }

        double max_tok_d = 256.0, temp_d = 0.0, top_p_d = 0.95, top_k_d = 40.0, min_p_d = 0.05, rep_d = 1.0, seed_d = 42.0;
        bool stream = false;
        json::get_number(body, 0, body.size(), "max_tokens", max_tok_d);
        json::get_number(body, 0, body.size(), "max_completion_tokens", max_tok_d);
        json::get_number(body, 0, body.size(), "temperature", temp_d);
        json::get_number(body, 0, body.size(), "top_p", top_p_d);
        json::get_number(body, 0, body.size(), "top_k", top_k_d);
        json::get_number(body, 0, body.size(), "min_p", min_p_d);
        json::get_number(body, 0, body.size(), "repeat_penalty", rep_d);
        json::get_number(body, 0, body.size(), "seed", seed_d);
        json::get_bool(body, 0, body.size(), "stream", stream);
        auto stops = json::parse_stop(body);

        int max_tokens = std::max(1, std::min(4096, (int)max_tok_d));
        SamplingParams sp;
        sp.temperature    = (float)temp_d;
        sp.top_p          = (float)top_p_d;
        sp.top_k          = (int)top_k_d;
        sp.min_p          = (float)min_p_d;
        sp.repeat_penalty = (float)rep_d;
        sp.seed           = (uint32_t)seed_d;

        std::lock_guard<std::mutex> lock(eng_mtx);
        const auto& cfg = eng->config();
        const auto& tok = eng->tokenizer();
        uint64_t req_id = ++req_counter;
        std::string id_str = (is_chat ? "chatcmpl-yoke-" : "cmpl-yoke-") + std::to_string(req_id);
        int64_t created = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        std::string model_id = cfg.name.empty() ? "yoke" : cfg.name;

        std::vector<int> prompt_toks = tok.encode(prompt, true);
        if (prompt_toks.empty()) prompt_toks.push_back(cfg.bos_id >= 0 ? cfg.bos_id : 0);
        if ((int)prompt_toks.size() >= eng->max_ctx()) {
            send_json(sock, 400, "Bad Request",
                      "{\"error\":{\"message\":\"Prompt token count exceeds configured context window (--ctx)\"}}");
            return;
        }
        max_tokens = std::min(max_tokens, eng->max_ctx() - (int)prompt_toks.size());
        eng->reset_state();

        if (stream) {
            std::string hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream; charset=utf-8\r\n"
                "Cache-Control: no-cache\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Connection: close\r\n\r\n";
            if (!send_all(sock, hdr.data(), hdr.size())) return;
            headers_sent = true;
        }

        Sampler sampler(sp.seed);
        std::vector<float> logits;
        std::vector<int> history = prompt_toks;

        auto tp0 = std::chrono::steady_clock::now();
        int next_tok = 0;
        if (sp.temperature <= 0.0f && sp.repeat_penalty == 1.0f) {
            next_tok = eng->prefill(prompt_toks, 0);
        } else {
            eng->prefill_logits(prompt_toks, 0, logits);
            next_tok = sampler.sample(logits, sp, history);
        }
        auto tp1 = std::chrono::steady_clock::now();
        double prompt_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

        auto is_eog = [&](int t) {
            for (int e : cfg.eog_ids) if (t == e) return true;
            return (t == cfg.eos_id);
        };

        std::string full_text;
        std::string utf8_pending;
        std::string finish_reason = "length";
        int n_gen = 0;
        int pos = (int)prompt_toks.size();

        auto emit_chunk = [&](const std::string& piece, const char* fin) -> bool {
            if (!stream) return true;
            std::ostringstream oss;
            if (is_chat) {
                oss << "data: {\"id\":\"" << id_str << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                    << created << ",\"model\":\"" << json::escape(model_id) << "\",\"choices\":[{\"index\":0,\"delta\":{";
                if (!piece.empty()) oss << "\"content\":\"" << json::escape(piece) << "\"";
                oss << "},\"finish_reason\":";
                if (fin) oss << "\"" << fin << "\""; else oss << "null";
                oss << "}]}\n\n";
            } else {
                oss << "data: {\"id\":\"" << id_str << "\",\"object\":\"text_completion\",\"created\":"
                    << created << ",\"model\":\"" << json::escape(model_id) << "\",\"choices\":[{\"index\":0,\"text\":\""
                    << json::escape(piece) << "\",\"finish_reason\":";
                if (fin) oss << "\"" << fin << "\""; else oss << "null";
                oss << "}]}\n\n";
            }
            std::string chunk = oss.str();
            return send_all(sock, chunk.data(), chunk.size());
        };

        auto td0 = std::chrono::steady_clock::now();
        for (int i = 0; i < max_tokens; ++i) {
            if (i > 0) {
                if (sp.temperature <= 0.0f && sp.repeat_penalty == 1.0f) {
                    next_tok = eng->decode_step(next_tok, pos++);
                } else {
                    eng->decode_step_logits(next_tok, pos++, logits);
                    next_tok = sampler.sample(logits, sp, history);
                }
            }
            if (is_eog(next_tok)) {
                finish_reason = "stop";
                break;
            }
            history.push_back(next_tok);
            n_gen++;
            std::string piece = tok.decode_token(next_tok);
            full_text += piece;

            bool hit_stop = false;
            for (const auto& st : stops) {
                if (full_text.size() >= st.size() &&
                    full_text.compare(full_text.size() - st.size(), st.size(), st) == 0) {
                    full_text.resize(full_text.size() - st.size());
                    finish_reason = "stop";
                    hit_stop = true;
                    break;
                }
            }
            if (hit_stop) break;
            if (stream) {
                utf8_pending += piece;
                std::string ready = utf8_take_complete(utf8_pending);
                if (!ready.empty() && !emit_chunk(ready, nullptr)) return;
            }
        }
        auto td1 = std::chrono::steady_clock::now();
        double decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        int dec_steps = std::max(1, n_gen - 1);
        double pp_tps = prompt_toks.size() / std::max(1e-6, prompt_ms / 1000.0);
        double tg_tps = dec_steps / std::max(1e-6, decode_ms / 1000.0);

        std::printf("[Server #%llu] %s | prompt=%zu tok (%.1f tok/s) | gen=%d tok (%.1f tok/s) | stream=%s\n",
                    (unsigned long long)req_id, is_chat ? "/v1/chat/completions" : "/v1/completions",
                    prompt_toks.size(), pp_tps, n_gen, tg_tps, stream ? "true" : "false");
        std::fflush(stdout);

        if (stream) {
            if (!utf8_pending.empty()) {
                emit_chunk(utf8_pending, nullptr);
                utf8_pending.clear();
            }
            emit_chunk("", finish_reason.c_str());
            const char* done = "data: [DONE]\n\n";
            send_all(sock, done, std::strlen(done));
            return;
        }

        std::ostringstream oss;
        if (is_chat) {
            oss << "{\"id\":\"" << id_str << "\",\"object\":\"chat.completion\",\"created\":" << created
                << ",\"model\":\"" << json::escape(model_id) << "\","
                << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                << json::escape(full_text) << "\"},\"finish_reason\":\"" << finish_reason << "\"}],"
                << "\"usage\":{\"prompt_tokens\":" << prompt_toks.size()
                << ",\"completion_tokens\":" << n_gen
                << ",\"total_tokens\":" << (prompt_toks.size() + n_gen) << "},"
                << "\"timings\":{\"prompt_n\":" << prompt_toks.size()
                << ",\"prompt_ms\":" << prompt_ms
                << ",\"prompt_per_second\":" << pp_tps
                << ",\"predicted_n\":" << n_gen
                << ",\"predicted_ms\":" << decode_ms
                << ",\"predicted_per_second\":" << tg_tps << "}}";
        } else {
            oss << "{\"id\":\"" << id_str << "\",\"object\":\"text_completion\",\"created\":" << created
                << ",\"model\":\"" << json::escape(model_id) << "\","
                << "\"choices\":[{\"index\":0,\"text\":\"" << json::escape(full_text)
                << "\",\"finish_reason\":\"" << finish_reason << "\"}],"
                << "\"usage\":{\"prompt_tokens\":" << prompt_toks.size()
                << ",\"completion_tokens\":" << n_gen
                << ",\"total_tokens\":" << (prompt_toks.size() + n_gen) << "},"
                << "\"timings\":{\"prompt_n\":" << prompt_toks.size()
                << ",\"prompt_ms\":" << prompt_ms
                << ",\"prompt_per_second\":" << pp_tps
                << ",\"predicted_n\":" << n_gen
                << ",\"predicted_ms\":" << decode_ms
                << ",\"predicted_per_second\":" << tg_tps << "}}";
        }
        send_json(sock, 200, "OK", oss.str());
        } catch (const std::exception& e) {
            if (!headers_sent) {
                send_json(sock, 500, "Internal Server Error",
                          std::string("{\"error\":{\"message\":\"") + json::escape(e.what()) + "\"}}");
            }
        }
    }

    void serve(const std::string& host, int port) {
#ifdef _WIN32
        WSADATA wsa{};
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
            throw std::runtime_error("WSAStartup failed");
        }
        SOCKET srv = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (srv == INVALID_SOCKET) throw std::runtime_error("socket() failed");

        int optval = 1;
        ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, (const char*)&optval, sizeof(optval));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons((u_short)port);
        if (host.empty() || host == "0.0.0.0") {
            addr.sin_addr.s_addr = INADDR_ANY;
        } else {
            ::inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
        }
        if (::bind(srv, (sockaddr*)&addr, sizeof(addr)) == SOCKET_ERROR) {
            ::closesocket(srv);
            throw std::runtime_error("bind() failed on " + host + ":" + std::to_string(port));
        }
        if (::listen(srv, 16) == SOCKET_ERROR) {
            ::closesocket(srv);
            throw std::runtime_error("listen() failed");
        }

        const auto& cfg = eng->config();
        std::printf("\n[Yoke Server] Listening on http://%s:%d (OpenAI-compatible API)\n", host.c_str(), port);
        std::printf("[Yoke Server] Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/completions\n");
        std::printf("[Yoke Server] Model: %s (%s)\n", cfg.name.c_str(), cfg.arch.c_str());
        std::fflush(stdout);

        while (true) {
            sockaddr_in cli{};
            int clen = sizeof(cli);
            SOCKET cs = ::accept(srv, (sockaddr*)&cli, &clen);
            if (cs == INVALID_SOCKET) continue;
            DWORD rcv_timeout_ms = 30000;
            ::setsockopt(cs, SOL_SOCKET, SO_RCVTIMEO, (const char*)&rcv_timeout_ms, sizeof(rcv_timeout_ms));

            std::string method, path, body;
            if (read_http_request(cs, method, path, body)) {
                if (method == "OPTIONS") {
                    const char* cors =
                        "HTTP/1.1 204 No Content\r\n"
                        "Access-Control-Allow-Origin: *\r\n"
                        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                        "Connection: close\r\n\r\n";
                    send_all(cs, cors, std::strlen(cors));
                } else if (method == "GET" && (path == "/health" || path == "/")) {
                    std::string h = "{\"status\":\"ok\",\"engine\":\"yoke.cpp\",\"model\":\"" +
                                    json::escape(cfg.name) + "\",\"arch\":\"" + json::escape(cfg.arch) + "\"}";
                    send_json(cs, 200, "OK", h);
                } else if (method == "GET" && (path == "/v1/models" || path == "/models")) {
                    std::string m = "{\"object\":\"list\",\"data\":[{\"id\":\"" +
                                    json::escape(cfg.name) + "\",\"object\":\"model\",\"owned_by\":\"yoke.cpp\"}]}";
                    send_json(cs, 200, "OK", m);
                } else if (method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions")) {
                    handle_generation(cs, body, true);
                } else if (method == "POST" && (path == "/v1/completions" || path == "/completions")) {
                    handle_generation(cs, body, false);
                } else {
                    send_json(sock_err_guard(cs), 404, "Not Found", "{\"error\":{\"message\":\"Not Found\"}}");
                }
            }
            ::closesocket(cs);
        }
        ::closesocket(srv);
        WSACleanup();
#endif
    }

private:
#ifdef _WIN32
    static SOCKET sock_err_guard(SOCKET s) { return s; }
#endif
};

} // namespace yoke
