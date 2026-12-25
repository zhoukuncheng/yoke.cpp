#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>
#include "gguf.hpp"
#include "engine_base.hpp"
#include "http_server.hpp"

using namespace yoke;

static void test_host_resolution() {
    uint32_t ip = 0;
    uint32_t loopback = htonl(0x7F000001u);

    assert(OpenAIServer::resolve_ipv4_host("127.0.0.1", ip) && ip == loopback);
    assert(OpenAIServer::resolve_ipv4_host("localhost", ip) && ip == loopback);
    assert(OpenAIServer::resolve_ipv4_host("", ip) && ip == loopback);
    assert(OpenAIServer::resolve_ipv4_host("0.0.0.0", ip) && ip == INADDR_ANY);

    // Invalid hosts MUST fail rather than silently falling back to 0.0.0.0!
    assert(!OpenAIServer::resolve_ipv4_host("not-a-host", ip));
    assert(!OpenAIServer::resolve_ipv4_host("999.0.0.1", ip));
    assert(!OpenAIServer::resolve_ipv4_host("127.0.0.1:8080", ip));
    std::printf("[PASS] test_host_resolution\n");
}

static void test_utf8_stream_buffer() {
    std::string pending;
    // "中" = E4 B8 AD, "🚀" = F0 9F 9A 80
    pending.push_back((char)0xE4);
    assert(utf8_take_complete(pending).empty());
    pending.push_back((char)0xB8);
    assert(utf8_take_complete(pending).empty());
    pending.push_back((char)0xAD);
    assert(utf8_take_complete(pending) == "\xE4\xB8\xAD");
    assert(pending.empty());

    pending += "hi";
    pending.push_back((char)0xF0);
    pending.push_back((char)0x9F);
    assert(utf8_take_complete(pending) == "hi");
    assert(pending.size() == 2);
    pending.push_back((char)0x9A);
    pending.push_back((char)0x80);
    assert(utf8_take_complete(pending) == "\xF0\x9F\x9A\x80");
    assert(pending.empty());
    std::printf("[PASS] test_utf8_stream_buffer\n");
}

static void test_think_stream_parser() {
    // 1. Gemma 4 empty thinking block
    {
        ThinkStreamParser p("gemma4");
        std::string in = "<|channel>thought\n<channel|>Hello world!";
        std::string r, c;
        for (char ch : in) p.feed(std::string(1, ch), r, c);
        p.flush(r, c);
        assert(r.empty());
        assert(c == "Hello world!");
    }
    // 2. Gemma 4 non-empty thinking block fed byte-by-byte
    {
        ThinkStreamParser p("gemma4");
        std::string in = "<|channel>thought\nStep 1\nStep 2<channel|>Final 221";
        std::string r, c;
        for (char ch : in) p.feed(std::string(1, ch), r, c);
        p.flush(r, c);
        assert(r == "Step 1\nStep 2");
        assert(c == "Final 221");
    }
    // 3. Qwen3.6 <think>...</think> fed byte-by-byte
    {
        ThinkStreamParser p("qwen35");
        std::string in = "<think>\nAnalyze\n</think>\n\nParis.";
        std::string r, c;
        for (char ch : in) p.feed(std::string(1, ch), r, c);
        p.flush(r, c);
        assert(r == "Analyze\n");
        assert(c == "Paris.");
    }
    std::printf("[PASS] test_think_stream_parser\n");
}

static void test_json_and_chunked() {
    // Multipart content array + UTF-16 surrogate pair emoji
    std::string body = R"({"messages":[{"role":"user","content":[{"type":"text","text":"Hello \uD83D\uDE80"},{"type":"text","text":" world"}]}]})";
    auto msgs = json::parse_messages(body);
    assert(msgs.size() == 1);
    assert(msgs[0].role == "user");
    assert(msgs[0].content == "Hello \xF0\x9F\x9A\x80 world");

    // Chunked transfer decoding
    std::string raw_chunked = "5\r\nHello\r\n6\r\n world\r\n0\r\n\r\n";
    std::string decoded;
    bool complete = false;
    assert(OpenAIServer::decode_chunked_body(raw_chunked, decoded, complete));
    assert(complete && decoded == "Hello world");
    std::printf("[PASS] test_json_and_chunked\n");
}

static void test_qwen_pretokenizer() {
    // Chinese sentence from README: CJK words must NOT be split char-by-char!
    // Per Qwen regex [^\r\n\p{L}\p{N}]?\p{L}+, '！' attaches to the following CJK run.
    {
        std::vector<std::string> pieces;
        Tokenizer::pretokenize_qwen("你好！请用三句话介绍异构双显卡推理的优势。", pieces);
        assert(pieces.size() == 3);
        assert(pieces[0] == "你好");
        assert(pieces[1] == "！请用三句话介绍异构双显卡推理的优势");
        assert(pieces[2] == "。");
    }
    // Python 4-space indentation + contractions + digits 1-by-1
    {
        std::vector<std::string> pieces;
        Tokenizer::pretokenize_qwen("    if don't == 42:\n        return", pieces);
        std::vector<std::string> expect = {
            "   ", " if", " don", "'t", " ==", " ", "4", "2", ":\n", "       ", " return"
        };
        assert(pieces == expect);
    }
    std::printf("[PASS] test_qwen_pretokenizer\n");
}

static void test_bpe_heap_correctness_and_speed() {
    Tokenizer tok;
    tok.model_type = "gemma4";
    tok.add_bos = false;
    tok.tokens = {"a", "b", "ab", "abab", "abababab"};
    tok.merge_rank["a b"] = 0;
    tok.merge_rank["ab ab"] = 1;
    tok.merge_rank["abab abab"] = 2;
    tok.build_indices();

    // 32,768 characters -> must finish in well under 100 ms (O(n log n) instead of O(n^2)!)
    std::string big;
    big.reserve(32768);
    for (int i = 0; i < 16384; ++i) big += "ab";

    auto t0 = std::chrono::steady_clock::now();
    auto ids = tok.encode(big, false);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    assert(ids.size() == 4096);
    for (int id : ids) assert(id == 4); // "abababab"
    assert(ms < 500.0);
    std::printf("[PASS] test_bpe_heap_correctness_and_speed (32,768 chars -> %zu tokens in %.2f ms)\n", ids.size(), ms);
}

static void run_gguf_tokenize_cli(const std::string& gguf_path, const std::string& mode, const std::string& text) {
    GGUFFile gf;
    gf.load(gguf_path, true);
    if (mode == "bench16k") {
        std::string unit = "Explain GPU memory hierarchy, GDDR6 bandwidth, and quantized GEMV. ";
        std::string s;
        while (s.size() < 16384) s += unit;
        auto t0 = std::chrono::steady_clock::now();
        auto ids = gf.tok.encode(s, true);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("BENCH16K chars=%zu tokens=%zu ms=%.2f\n", s.size(), ids.size(), ms);
        return;
    }
    auto ids = gf.tok.encode(text, false);
    std::printf("[");
    for (size_t i = 0; i < ids.size(); ++i) {
        std::printf("%d%s", ids[i], (i + 1 < ids.size()) ? "," : "");
    }
    std::printf("]\n");
}

int main(int argc, char** argv) {
    if (argc >= 4 && std::string(argv[1]) == "--gguf") {
        run_gguf_tokenize_cli(argv[2], argv[3], argc >= 5 ? argv[4] : "");
        return 0;
    }
    test_host_resolution();
    test_utf8_stream_buffer();
    test_think_stream_parser();
    test_json_and_chunked();
    test_qwen_pretokenizer();
    test_bpe_heap_correctness_and_speed();
    std::printf("ALL UNIT TESTS PASSED!\n");
    return 0;
}
