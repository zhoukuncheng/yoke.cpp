#pragma once
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
using SOCKET = int;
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
#include <random>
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
                        // Handle UTF-16 surrogate pairs (e.g. emojis \uD83D\uDE00)
                        if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= s.size() && s[p] == '\\' && s[p + 1] == 'u') {
                            uint32_t lo = (uint32_t)std::strtoul(s.substr(p + 2, 4).c_str(), nullptr, 16);
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                                p += 6;
                            }
                        }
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

inline bool get_content_text(const std::string& s, size_t beg, size_t end, const std::string& key, std::string& out) {
    size_t vp = 0;
    if (!find_key_value(s, beg, end, key, vp)) return false;
    skip_ws(s, vp);
    if (vp >= end) return false;
    if (s[vp] == '"') {
        return parse_string(s, vp, out);
    }
    if (s[vp] == '[') {
        // OpenAI multimodal content-parts array: [{"type":"text","text":"..."}, ...]
        out.clear();
        ++vp;
        while (vp < end) {
            skip_ws(s, vp);
            if (vp >= end || s[vp] == ']') break;
            if (s[vp] == ',') { ++vp; continue; }
            if (s[vp] == '{') {
                size_t pb = vp;
                int d = 1;
                ++vp;
                while (vp < end && d > 0) {
                    if (s[vp] == '"') { std::string dummy; parse_string(s, vp, dummy); continue; }
                    if (s[vp] == '{') d++;
                    else if (s[vp] == '}') d--;
                    ++vp;
                }
                std::string part_txt;
                if (get_string(s, pb, vp, "text", part_txt)) {
                    out += part_txt;
                }
            } else {
                ++vp;
            }
        }
        return true;
    }
    return false;
}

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
        get_content_text(s, obj_beg, obj_end, "content", m.content);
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

// Streaming & non-streaming reasoning/thinking channel parser (matches llama-server behavior!):
//   - Gemma 4: `<|channel>thought\n...<channel|>` -> stripped if empty, or routed to `reasoning_content`
//   - Qwen3.5/3.6: `<think>\n...\n</think>` -> stripped if empty, or routed to `reasoning_content`
class ThinkStreamParser {
public:
    enum class Mode { NONE, GEMMA4, QWEN };
    enum class State { INIT, IN_HEADER, IN_THINK, AFTER_THINK_WS, IN_CONTENT };

    Mode mode = Mode::NONE;
    State state = State::IN_CONTENT;
    std::string open_tag;
    std::string close_tag;
    std::string buf;
    bool reasoning_started = false;

    explicit ThinkStreamParser(const std::string& arch) {
        if (arch == "gemma4") {
            mode = Mode::GEMMA4;
            open_tag = "<|channel>";
            close_tag = "<channel|>";
            state = State::INIT;
        } else if (arch == "qwen35" || arch == "qwen35moe") {
            mode = Mode::QWEN;
            open_tag = "<think>";
            close_tag = "</think>";
            state = State::INIT;
        }
    }

    static size_t partial_suffix_len(const std::string& s, const std::string& tag) {
        size_t max_k = std::min(s.size(), tag.size() - 1);
        for (size_t k = max_k; k >= 1; --k) {
            if (s.compare(s.size() - k, k, tag, 0, k) == 0) return k;
        }
        return 0;
    }

    void emit_reasoning(const std::string& s, std::string& out_reasoning) {
        if (s.empty()) return;
        size_t start = 0;
        if (!reasoning_started) {
            while (start < s.size() && (s[start] == '\n' || s[start] == '\r')) ++start;
            if (start == s.size()) return;
            reasoning_started = true;
        }
        out_reasoning.append(s, start, s.size() - start);
    }

    void feed(const std::string& piece, std::string& out_reasoning, std::string& out_content) {
        if (mode == Mode::NONE) {
            out_content += piece;
            return;
        }
        buf += piece;
        bool progress = true;
        while (progress && !buf.empty()) {
            progress = false;
            if (state == State::INIT) {
                if (buf.size() < open_tag.size()) {
                    if (open_tag.compare(0, buf.size(), buf) == 0) break; // wait for more
                    state = State::IN_CONTENT;
                    progress = true;
                } else if (buf.compare(0, open_tag.size(), open_tag) == 0) {
                    buf.erase(0, open_tag.size());
                    state = (mode == Mode::GEMMA4) ? State::IN_HEADER : State::IN_THINK;
                    reasoning_started = false;
                    progress = true;
                } else {
                    state = State::IN_CONTENT;
                    progress = true;
                }
            } else if (state == State::IN_HEADER) {
                // Gemma 4 emits "thought\n" right after "<|channel>"
                size_t nl = buf.find('\n');
                size_t cl = buf.find(close_tag);
                if (cl != std::string::npos && (nl == std::string::npos || cl < nl)) {
                    buf.erase(0, cl + close_tag.size());
                    state = State::AFTER_THINK_WS;
                    progress = true;
                } else if (nl != std::string::npos) {
                    buf.erase(0, nl + 1);
                    state = State::IN_THINK;
                    progress = true;
                } else if (buf.size() > 32) {
                    // Unexpected header without newline; fall through to IN_THINK
                    state = State::IN_THINK;
                    progress = true;
                }
            } else if (state == State::IN_THINK) {
                size_t cl = buf.find(close_tag);
                if (cl != std::string::npos) {
                    emit_reasoning(buf.substr(0, cl), out_reasoning);
                    buf.erase(0, cl + close_tag.size());
                    state = State::AFTER_THINK_WS;
                    progress = true;
                } else {
                    size_t hold = partial_suffix_len(buf, close_tag);
                    if (buf.size() > hold) {
                        emit_reasoning(buf.substr(0, buf.size() - hold), out_reasoning);
                        buf.erase(0, buf.size() - hold);
                    }
                }
            } else if (state == State::AFTER_THINK_WS) {
                // Trim leading newlines directly following </think> or <channel|>
                size_t i = 0;
                while (i < buf.size() && (buf[i] == '\n' || buf[i] == '\r')) ++i;
                if (i > 0) buf.erase(0, i);
                if (!buf.empty()) {
                    state = State::IN_CONTENT;
                    progress = true;
                }
            } else { // IN_CONTENT
                // Also catch any unexpected subsequent thinking channel block mid-stream
                size_t op = buf.find(open_tag);
                if (op != std::string::npos) {
                    out_content.append(buf, 0, op);
                    buf.erase(0, op + open_tag.size());
                    state = (mode == Mode::GEMMA4) ? State::IN_HEADER : State::IN_THINK;
                    reasoning_started = false;
                    progress = true;
                    continue;
                }
                size_t hold = partial_suffix_len(buf, open_tag);
                if (buf.size() > hold) {
                    out_content.append(buf, 0, buf.size() - hold);
                    buf.erase(0, buf.size() - hold);
                }
            }
        }
    }

    void flush(std::string& out_reasoning, std::string& out_content) {
        if (buf.empty()) return;
        if (state == State::IN_THINK) {
            emit_reasoning(buf, out_reasoning);
        } else if (state == State::INIT || state == State::IN_CONTENT) {
            out_content += buf;
        }
        buf.clear();
    }
};

class OpenAIServer {
public:
    EngineBase* eng = nullptr;
    std::mutex eng_mtx;
    uint64_t req_counter = 0;
    std::vector<int> kv_cached_tokens;

    explicit OpenAIServer(EngineBase* engine) : eng(engine) {}

    static std::string strip_gemma4_thinking(const std::string& text) {
        std::string res;
        size_t pos = 0;
        while (pos < text.size()) {
            size_t op = text.find("<|channel>", pos);
            if (op == std::string::npos) {
                res.append(text, pos, text.size() - pos);
                break;
            }
            res.append(text, pos, op - pos);
            size_t cl = text.find("<channel|>", op + 10);
            if (cl == std::string::npos) break;
            pos = cl + 10;
        }
        size_t b = 0;
        while (b < res.size() && (res[b] == ' ' || res[b] == '\t' || res[b] == '\r' || res[b] == '\n')) ++b;
        size_t e = res.size();
        while (e > b && (res[e - 1] == ' ' || res[e - 1] == '\t' || res[e - 1] == '\r' || res[e - 1] == '\n')) --e;
        return res.substr(b, e - b);
    }

    static std::string strip_qwen_thinking(const std::string& text) {
        size_t cl = text.find("</think>");
        if (cl == std::string::npos) return text;
        size_t b = cl + 8;
        while (b < text.size() && (text[b] == '\r' || text[b] == '\n' || text[b] == ' ')) ++b;
        return text.substr(b);
    }

    std::string format_chat_prompt(const std::vector<json::ChatMessage>& msgs, bool enable_thinking) const {
        const auto& cfg = eng->config();
        const auto& tok = eng->tokenizer();
        std::string out;
        bool last_is_assistant = (!msgs.empty() && msgs.back().role == "assistant");

        if (cfg.arch == "gemma4") {
            bool has_g4_turn = (tok.token_to_id.count("<|turn>") > 0);
            std::string sot = has_g4_turn ? "<|turn>" : "<start_of_turn>";
            std::string eot = has_g4_turn ? "<turn|>" : "<end_of_turn>";

            size_t start_idx = 0;
            bool has_sys = (!msgs.empty() && (msgs[0].role == "system" || msgs[0].role == "developer"));
            if (enable_thinking || has_sys) {
                out += sot + "system\n";
                if (enable_thinking) out += "<|think|>\n";
                if (has_sys) {
                    out += msgs[0].content;
                    start_idx = 1;
                }
                out += eot + "\n";
            }

            for (size_t i = start_idx; i < msgs.size(); ++i) {
                const auto& m = msgs[i];
                std::string role = (m.role == "assistant") ? "model" : m.role;
                bool is_last_cont = (last_is_assistant && i + 1 == msgs.size());
                std::string content = (role == "model" && !is_last_cont) ? strip_gemma4_thinking(m.content) : m.content;
                out += sot + role + "\n" + content;
                if (!is_last_cont) out += eot + "\n";
            }
            if (!last_is_assistant) out += sot + "model\n";
        } else {
            // Qwen3 / Qwen3.5 / Qwen3.6 ChatML format
            for (size_t i = 0; i < msgs.size(); ++i) {
                const auto& m = msgs[i];
                bool is_last_cont = (last_is_assistant && i + 1 == msgs.size());
                std::string content = (m.role == "assistant" && !is_last_cont) ? strip_qwen_thinking(m.content) : m.content;
                out += "<|im_start|>" + m.role + "\n" + content;
                if (!is_last_cont) out += "<|im_end|>\n";
            }
            if (!last_is_assistant) {
                out += "<|im_start|>assistant\n";
                if (!enable_thinking) out += "<think>\n\n</think>\n\n";
            }
        }
        return out;
    }

    static bool resolve_ipv4_host(const std::string& host, uint32_t& out_ip_net) {
        if (host == "0.0.0.0") {
            out_ip_net = INADDR_ANY;
            return true;
        }
        std::string h = (host.empty() || host == "localhost") ? "127.0.0.1" : host;
        in_addr a{};
        if (::inet_pton(AF_INET, h.c_str(), &a) != 1) {
            return false;
        }
        out_ip_net = a.s_addr;
        return true;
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

    static bool decode_chunked_body(const std::string& raw_body, std::string& decoded, bool& complete) {
        decoded.clear();
        complete = false;
        size_t p = 0;
        while (p < raw_body.size()) {
            size_t crlf = raw_body.find("\r\n", p);
            if (crlf == std::string::npos) return true; // need more bytes
            size_t chunk_sz = (size_t)std::strtoull(raw_body.c_str() + p, nullptr, 16);
            p = crlf + 2;
            if (chunk_sz == 0) {
                complete = true;
                return true;
            }
            if (p + chunk_sz + 2 > raw_body.size()) return true; // need more bytes
            decoded.append(raw_body, p, chunk_sz);
            p += chunk_sz + 2;
        }
        return true;
    }

    static bool read_http_request(SOCKET sock, std::string& method, std::string& path, std::string& body) {
        std::string raw;
        char buf[8192];
        size_t header_end = std::string::npos;
        size_t content_len = 0;
        bool is_chunked = false;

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
                    if (low.find("transfer-encoding:") != std::string::npos && low.find("chunked") != std::string::npos) {
                        is_chunked = true;
                    } else {
                        size_t cl = low.find("content-length:");
                        if (cl != std::string::npos) {
                            content_len = (size_t)std::strtoull(low.c_str() + cl + 15, nullptr, 10);
                        }
                    }
                    if (!is_chunked && raw.size() >= header_end + 4 + content_len) break;
                    if (is_chunked) {
                        bool done = false;
                        decode_chunked_body(raw.substr(header_end + 4), body, done);
                        if (done) break;
                    }
                }
            } else {
                if (!is_chunked && raw.size() >= header_end + 4 + content_len) break;
                if (is_chunked) {
                    bool done = false;
                    decode_chunked_body(raw.substr(header_end + 4), body, done);
                    if (done) break;
                }
            }
            if (raw.size() > 16 * 1024 * 1024) break;
        }
        if (header_end == std::string::npos) return false;
        if (!is_chunked) {
            if (raw.size() < header_end + 4 + content_len) return false;
            body = raw.substr(header_end + 4, content_len);
        } else {
            bool done = false;
            decode_chunked_body(raw.substr(header_end + 4), body, done);
            if (!done) return false;
        }

        size_t sp1 = raw.find(' ');
        size_t sp2 = (sp1 != std::string::npos) ? raw.find(' ', sp1 + 1) : std::string::npos;
        if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
        method = raw.substr(0, sp1);
        path   = raw.substr(sp1 + 1, sp2 - sp1 - 1);
        size_t qm = path.find('?');
        if (qm != std::string::npos) path.resize(qm);
        return true;
    }

    void handle_generation(SOCKET sock, const std::string& body, bool is_chat) {
        bool headers_sent = false;
        try {
        double max_tok_d = -1.0, temp_d = 0.0, top_p_d = 0.95, top_k_d = 40.0, min_p_d = 0.05, rep_d = 1.0, seed_d = 0.0;
        bool stream = false;
        bool enable_thinking = (eng->config().arch != "gemma4"); // default: Qwen3.6 thinking on, Gemma 4 thinking off unless requested
        bool has_max_tok = json::get_number(body, 0, body.size(), "max_tokens", max_tok_d);
        if (json::get_number(body, 0, body.size(), "max_completion_tokens", max_tok_d)) has_max_tok = true;
        json::get_number(body, 0, body.size(), "temperature", temp_d);
        json::get_number(body, 0, body.size(), "top_p", top_p_d);
        json::get_number(body, 0, body.size(), "top_k", top_k_d);
        json::get_number(body, 0, body.size(), "min_p", min_p_d);
        json::get_number(body, 0, body.size(), "repeat_penalty", rep_d);
        bool has_seed = json::get_number(body, 0, body.size(), "seed", seed_d);
        json::get_bool(body, 0, body.size(), "stream", stream);
        json::get_bool(body, 0, body.size(), "enable_thinking", enable_thinking);
        {
            size_t kw_pos = 0;
            if (json::find_key_value(body, 0, body.size(), "chat_template_kwargs", kw_pos)) {
                json::get_bool(body, kw_pos, body.size(), "enable_thinking", enable_thinking);
            }
        }
        auto stops = json::parse_stop(body);

        std::string prompt;
        if (is_chat) {
            auto msgs = json::parse_messages(body);
            if (msgs.empty()) {
                send_json(sock, 400, "Bad Request", "{\"error\":{\"message\":\"Missing or empty messages\"}}");
                return;
            }
            prompt = format_chat_prompt(msgs, enable_thinking);
        } else {
            if (!json::get_string(body, 0, body.size(), "prompt", prompt)) {
                send_json(sock, 400, "Bad Request", "{\"error\":{\"message\":\"Missing prompt\"}}");
                return;
            }
        }

        SamplingParams sp;
        sp.temperature    = (float)temp_d;
        sp.top_p          = (float)top_p_d;
        sp.top_k          = (int)top_k_d;
        sp.min_p          = (float)min_p_d;
        sp.repeat_penalty = (float)rep_d;
        if (has_seed) {
            sp.seed = (uint32_t)seed_d;
        } else {
            std::random_device rd;
            sp.seed = rd() ^ (uint32_t)std::chrono::steady_clock::now().time_since_epoch().count();
        }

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
        int avail_ctx = eng->max_ctx() - (int)prompt_toks.size();
        // OpenAI / llama-server convention: omitted, null, or <= 0 max_tokens generates up to context limit (EOS)!
        int max_tokens = (has_max_tok && max_tok_d > 0.0) ? std::min(avail_ctx, std::max(1, (int)max_tok_d)) : avail_ctx;

        // Exact Prefix KV-Cache Reuse for pure KV-cache models (e.g. Gemma 4 -> near-instant multi-turn TTFT!)
        int prefix_hit = 0;
        if (cfg.arch == "gemma4" && !kv_cached_tokens.empty() && prompt_toks.size() > 1) {
            int max_lcp = std::min((int)kv_cached_tokens.size(), (int)prompt_toks.size() - 1);
            int lcp = 0;
            while (lcp < max_lcp && kv_cached_tokens[lcp] == prompt_toks[lcp]) ++lcp;
            int min_ring = std::min(eng->max_ctx(), cfg.sliding_window + 128);
            if (lcp > 0 && (lcp == (int)kv_cached_tokens.size() || (int)kv_cached_tokens.size() <= min_ring)) {
                prefix_hit = lcp;
            }
        }
        if (prefix_hit == 0) {
            eng->reset_state();
        }
        // Invalidate cache BEFORE modifying VRAM KV state so mid-stream disconnect or exception
        // can NEVER leave stale kv_cached_tokens pointing to another session's overwritten KV!
        kv_cached_tokens.clear();
        std::vector<int> eval_toks(prompt_toks.begin() + prefix_hit, prompt_toks.end());

        if (stream) {
            std::string hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream; charset=utf-8\r\n"
                "Cache-Control: no-cache\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Connection: close\r\n\r\n";
            if (!send_all(sock, hdr.data(), hdr.size())) return;
            headers_sent = true;
            if (is_chat) {
                std::ostringstream role_oss;
                role_oss << "data: {\"id\":\"" << id_str << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                         << created << ",\"model\":\"" << json::escape(model_id)
                         << "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n";
                std::string rc = role_oss.str();
                if (!send_all(sock, rc.data(), rc.size())) return;
            }
        }

        Sampler sampler(sp.seed);
        std::vector<float> logits;
        std::vector<int> history = prompt_toks;

        auto tp0 = std::chrono::steady_clock::now();
        int next_tok = 0;
        if (sp.temperature <= 0.0f && sp.repeat_penalty == 1.0f) {
            next_tok = eng->prefill(eval_toks, prefix_hit);
        } else {
            eng->prefill_logits(eval_toks, prefix_hit, logits);
            next_tok = sampler.sample(logits, sp, history);
        }
        auto tp1 = std::chrono::steady_clock::now();
        double prompt_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

        auto is_eog = [&](int t) {
            for (int e : cfg.eog_ids) if (t == e) return true;
            return (t == cfg.eos_id);
        };

        std::string full_reasoning;
        std::string full_content;
        std::string utf8_pending;
        ThinkStreamParser think_parser(is_chat ? cfg.arch : "");
        std::string finish_reason = "length";
        int n_gen = 0;
        int pos = (int)prompt_toks.size();

        auto emit_chunk = [&](const std::string& reasoning_piece, const std::string& content_piece, const char* fin) -> bool {
            if (!stream) return true;
            if (reasoning_piece.empty() && content_piece.empty() && !fin) return true;
            std::ostringstream oss;
            if (is_chat) {
                oss << "data: {\"id\":\"" << id_str << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                    << created << ",\"model\":\"" << json::escape(model_id) << "\",\"choices\":[{\"index\":0,\"delta\":{";
                bool first_f = true;
                if (!reasoning_piece.empty()) {
                    oss << "\"reasoning_content\":\"" << json::escape(reasoning_piece) << "\"";
                    first_f = false;
                }
                if (!content_piece.empty()) {
                    if (!first_f) oss << ",";
                    oss << "\"content\":\"" << json::escape(content_piece) << "\"";
                }
                oss << "},\"finish_reason\":";
                if (fin) oss << "\"" << fin << "\""; else oss << "null";
                oss << "}]}\n\n";
            } else {
                oss << "data: {\"id\":\"" << id_str << "\",\"object\":\"text_completion\",\"created\":"
                    << created << ",\"model\":\"" << json::escape(model_id) << "\",\"choices\":[{\"index\":0,\"text\":\""
                    << json::escape(content_piece) << "\",\"finish_reason\":";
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
            std::string raw_piece = tok.decode_token(next_tok);
            utf8_pending += raw_piece;
            std::string ready_utf8 = utf8_take_complete(utf8_pending);
            if (ready_utf8.empty()) continue;

            std::string r_out, c_out;
            think_parser.feed(ready_utf8, r_out, c_out);
            full_reasoning += r_out;
            full_content += c_out;

            bool hit_stop = false;
            for (const auto& st : stops) {
                if (full_content.size() >= st.size() &&
                    full_content.compare(full_content.size() - st.size(), st.size(), st) == 0) {
                    full_content.resize(full_content.size() - st.size());
                    finish_reason = "stop";
                    hit_stop = true;
                    break;
                }
            }
            if (hit_stop) break;
            if (stream && !emit_chunk(r_out, c_out, nullptr)) return;
        }
        {
            std::string r_tail, c_tail;
            if (!utf8_pending.empty()) {
                think_parser.feed(utf8_pending, r_tail, c_tail);
                utf8_pending.clear();
            }
            think_parser.flush(r_tail, c_tail);
            full_reasoning += r_tail;
            full_content += c_tail;
            if (stream && (!r_tail.empty() || !c_tail.empty())) {
                emit_chunk(r_tail, c_tail, nullptr);
            }
        }
        auto td1 = std::chrono::steady_clock::now();
        if (cfg.arch == "gemma4") {
            kv_cached_tokens.assign(history.begin(), history.begin() + std::min((int)history.size(), pos));
        }
        double decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        int dec_steps = std::max(1, n_gen - 1);
        double pp_tps = eval_toks.size() / std::max(1e-6, prompt_ms / 1000.0);
        double tg_tps = dec_steps / std::max(1e-6, decode_ms / 1000.0);

        std::printf("[Server #%llu] %s | prompt=%zu tok (cached=%d, eval=%zu @ %.1f tok/s) | gen=%d tok (%.1f tok/s) | finish=%s | stream=%s\n",
                    (unsigned long long)req_id, is_chat ? "/v1/chat/completions" : "/v1/completions",
                    prompt_toks.size(), prefix_hit, eval_toks.size(), pp_tps, n_gen, tg_tps, finish_reason.c_str(), stream ? "true" : "false");
        std::fflush(stdout);

        if (stream) {
            emit_chunk("", "", finish_reason.c_str());
            const char* done = "data: [DONE]\n\n";
            send_all(sock, done, std::strlen(done));
            return;
        }

        std::ostringstream oss;
        if (is_chat) {
            oss << "{\"id\":\"" << id_str << "\",\"object\":\"chat.completion\",\"created\":" << created
                << ",\"model\":\"" << json::escape(model_id) << "\","
                << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                << json::escape(full_content) << "\"";
            if (!full_reasoning.empty()) {
                oss << ",\"reasoning_content\":\"" << json::escape(full_reasoning) << "\"";
            }
            oss << "},\"finish_reason\":\"" << finish_reason << "\"}],"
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
                << "\"choices\":[{\"index\":0,\"text\":\"" << json::escape(full_content)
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
        uint32_t bind_ip = 0;
        if (!resolve_ipv4_host(host, bind_ip)) {
            ::closesocket(srv);
            WSACleanup();
            throw std::runtime_error("Invalid IPv4 --host address: '" + host +
                                     "' (use 127.0.0.1, localhost, or 0.0.0.0)");
        }
        addr.sin_addr.s_addr = bind_ip;
        if (bind_ip == INADDR_ANY) {
            std::fprintf(stderr, "[Yoke Server] Warning: binding to 0.0.0.0 exposes unauthenticated API on all network interfaces.\n");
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
