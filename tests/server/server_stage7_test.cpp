// tests/program/serve_cpp_stage7_test.cpp - Stage 7 unit tests: minja Jinja2, Qwen4 encoder, SSRF, WebP, GDSF arbitrator.
#include "arbitrator.hpp"
#include "config.hpp"
#include "dialect.hpp"
#include "hub.hpp"
#include "jinja_engine.hpp"
#include "multimodal.hpp"
#include "security.hpp"

#include "moengine/json.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace moengine::program::serve_cpp;

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        std::printf("ok   %s\n", msg);
    } else {
        std::printf("FAIL %s\n", msg);
        ++g_fail;
    }
}

void test_minja_jinja_templates() {
    // 1. AddressedAtem (Muse-style) Jinja2 template with reasoning_effort, cutoff_date, tool naming,
    //    mapping-typed tool_call.function.arguments, and <|patch|> wrap
    TemplateContext mctx;
    mctx.chat_template =
        "{{ bos_token }}"
        "<|start|>system<|message|>Cutoff: {{ cutoff_date }}; effort={{ reasoning_effort }}<|eot|>"
        "{% for m in messages %}"
        "{% if m.role == 'user' %}<|start|>user<|message|>{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}{% if p.type == 'image' %}<|patch|>{% else %}{{ p.text }}{% endif %}{% endfor %}{% endif %}<|eot|>{% endif %}"
        "{% if m.role == 'assistant' and m.tool_calls %}{% for tc in m.tool_calls %}{% set args = tc.function.arguments %}{% if args is not mapping %}{{ raise_exception('arguments must be a mapping') }}{% endif %}<|start|>assistant to={{ tc.function.name }}<|message|><atem:invoke name=\"{{ tc.function.name }}\">{% for k, v in args.items() %}<atem:parameter name=\"{{ k }}\">{{ v }}</atem:parameter>{% endfor %}</atem:invoke><|eot|>{% endfor %}{% endif %}"
        "{% if m.role == 'tool' %}<|start|>tool {{ m.name }}<|message|>{{ m.content }}<|eot|>{% endif %}"
        "{% endfor %}"
        "<|start|>assistant";

    moengine::Json msgs;
    std::string jerr;
    check(moengine::parse_json(
              R"([
                {"role":"user","content":[{"type":"text","text":"Describe: "},{"type":"image"}]},
                {"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"lookup","arguments":"{\"key\":\"abc\",\"limit\":5}"}}]},
                {"role":"tool","tool_call_id":"c1","content":"42"}
              ])",
              msgs, jerr),
          "parse Muse test messages");

    ChatPromptOptions opts;
    opts.reasoning_effort = "high";
    bool used = false;
    std::string prompt, err;
    std::vector<std::string> stops;
    check(render_chat_prompt_exact(DialectKind::AddressedAtem, mctx, msgs, opts, used, prompt, stops, err) && used,
          "minja renders AddressedAtem Jinja2 template");
    check(prompt.find("<|begin_of_text|>") == 0, "AddressedAtem default bos_token injected");
    check(prompt.find("Cutoff: 2026-02-28; effort=high") != std::string::npos, "AddressedAtem cutoff_date + effort");
    check(prompt.find("<|image_start|><|patch|><|image_end|>") != std::string::npos, "AddressedAtem wraps <|patch|>");
    check(prompt.find("<atem:invoke name=\"lookup\"><atem:parameter name=\"key\">abc</atem:parameter><atem:parameter name=\"limit\">5</atem:parameter></atem:invoke>") != std::string::npos,
          "AddressedAtem normalizes string tool arguments to mapping");
    check(prompt.find("<|start|>tool lookup<|message|>42<|eot|>") != std::string::npos,
          "AddressedAtem infers tool name from preceding assistant tool_calls");

    // 2. OpensourceXml (Hy4-style) Jinja2 template with no_think + tool_calls object normalization
    TemplateContext hctx;
    hctx.chat_template =
        "{% for m in messages %}"
        "<｜hy_start:opensource｜>{{ m.role }}<｜hy_middle:opensource｜>"
        "{% if m.tool_calls %}{% for c in m.tool_calls %}{{ c.function.name }}({{ c.function.arguments.city }}){% endfor %}{% else %}{{ m.content }}{% endif %}"
        "<｜hy_end:opensource｜>"
        "{% endfor %}"
        "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>{% if reasoning_effort == 'no_think' %}<think:opensource></think:opensource>{% else %}<think:opensource>{% endif %}";

    moengine::Json hmsgs;
    check(moengine::parse_json(
              R"([
                {"role":"user","content":"weather?"},
                {"role":"assistant","content":"","tool_calls":[{"id":"1","type":"function","function":{"name":"get_wx","arguments":"{\"city\":\"NYC\"}"}}]}
              ])",
              hmsgs, jerr),
          "parse Hy4 test messages");
    ChatPromptOptions hopts;
    hopts.has_enable_thinking = true;
    hopts.enable_thinking = false;
    check(render_chat_prompt_exact(DialectKind::OpensourceXml, hctx, hmsgs, hopts, used, prompt, stops, err) && used,
          "minja renders OpensourceXml Jinja2 template");
    check(prompt.find("get_wx(NYC)") != std::string::npos, "OpensourceXml normalizes string tool arguments to object");
    check(prompt.find("<think:opensource></think:opensource>") != std::string::npos,
          "OpensourceXml maps enable_thinking=false to no_think");

    // 2b. MessageBlock Jinja2 template (matching official Inkling-2-Mini chat_template.jinja) vs built-in fallback
    {
        TemplateContext mbctx;
        mbctx.chat_template = R"jinja({%- set effort_map = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99} -%}
{%- set role_token = {"user": "<|message_user|>", "assistant": "<|message_model|>", "system": "<|message_system|>", "tool": "<|message_tool|>"} -%}
{%- macro emit_thinking_effort() -%}
{%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.9 -%}
{%- if eff is string -%}{%- set num = effort_map[eff | trim] -%}{%- else -%}{%- set num = eff | float -%}{%- endif -%}
{{- "<|message_system|><|content_text|>Thinking effort level: " -}}
{%- if num == 0.0 -%}0{%- else -%}{{ num }}{%- endif -%}
{{- "<|end_message|>" -}}
{%- endmacro -%}
{%- if tools -%}
{%- set tool_state = namespace(specs=[]) -%}
{%- for tool in tools -%}
{%- set fn = tool.function if tool.function is defined else tool -%}
{%- set spec = {"description": (fn.description if fn.description is defined and fn.description else ""), "name": fn.name, "parameters": (fn.parameters if fn.parameters is defined and fn.parameters else {}), "type": (tool.type if tool.type is defined and tool.type else "function")} -%}
{%- set tool_state.specs = tool_state.specs + [spec] -%}
{%- endfor -%}
{{- "<|message_system|>tool_declare<|content_xml|>" ~ (tool_state.specs | tojson(sort_keys=true, separators=(",", ":"))) ~ "<|end_message|>" -}}
{%- endif -%}
{%- set state = namespace(effort_emitted=false) -%}
{%- for message in messages -%}
{%- if not state.effort_emitted and message.role != "system" -%}{{- emit_thinking_effort() -}}{%- set state.effort_emitted = true -%}{%- endif -%}
{%- set rtok = role_token[message.role] ~ (message.name if message.role == "tool" and message.name is defined and message.name else "") -%}
{%- if message.role == "assistant" and message.reasoning_content is defined and message.reasoning_content -%}
{{- rtok ~ "<|content_thinking|>" ~ message.reasoning_content ~ "<|end_message|>" -}}
{%- endif -%}
{%- if message.content is string and (message.content or not (message.role == "assistant" and (message.tool_calls or message.reasoning_content))) -%}
{{- rtok ~ "<|content_text|>" ~ message.content ~ "<|end_message|>" -}}
{%- endif -%}
{%- if message.role == "assistant" and message.tool_calls -%}
{%- for tc in message.tool_calls -%}
{%- set fn = tc.function -%}
{{- "<|message_model|>" ~ fn.name ~ '<|content_invoke_tool_json|>{"name":' ~ (fn.name | tojson(sort_keys=true, separators=(",", ":"))) ~ ',"args":{' -}}
{%- for key, value in fn.arguments | dictsort(case_sensitive=true) -%}
{{- (key | tojson) ~ ":" ~ (value | tojson(separators=(",", ":"))) -}}{%- if not loop.last -%},{%- endif -%}
{%- endfor -%}
{{- "}}<|end_message|>" -}}
{%- endfor -%}
{%- endif -%}
{%- if message.role == "assistant" -%}{{- "<|content_model_end_sampling|>" -}}{%- endif -%}
{%- endfor -%}
{%- if not state.effort_emitted -%}{{- emit_thinking_effort() -}}{%- endif -%})jinja";

        moengine::Json mbmsgs, mbtools;
        check(moengine::parse_json(
                  R"([
                    {"role":"developer","content":"Be concise."},
                    {"role":"user","content":"weather in SF?"},
                    {"role":"assistant","content":"","reasoning_content":"check weather","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_wx","arguments":"{\"unit\":\"c\",\"city\":\"SF\"}"}}]},
                    {"role":"tool","tool_call_id":"c1","name":"get_wx","content":"18C"}
                  ])",
                  mbmsgs, jerr),
              "parse MessageBlock test messages");
        check(moengine::parse_json(
                  R"([{"type":"function","function":{"name":"get_wx","description":"weather","parameters":{"type":"object"}}}])",
                  mbtools, jerr),
              "parse MessageBlock test tools");

        ChatPromptOptions mbopts;
        mbopts.tools = &mbtools;
        mbopts.reasoning_effort = "low";
        std::string exact_p, fallback_p;
        std::vector<std::string> exact_s, fallback_s;
        check(render_chat_prompt_exact(DialectKind::MessageBlock, mbctx, mbmsgs, mbopts, used, exact_p, exact_s, err) && used,
              "minja renders MessageBlock Jinja2 template");
        check(render_chat_prompt(DialectKind::MessageBlock, mbmsgs, mbopts, fallback_p, fallback_s, err),
              "built-in MessageBlock prompt renderer succeeds");
        check(exact_p == fallback_p, "MessageBlock exact Jinja matches built-in fallback byte-for-byte");
        check(exact_p.find("Thinking effort level: 0.2<|end_message|>") != std::string::npos,
              "MessageBlock reasoning_effort=low -> 0.2");
        check(exact_p.find("\"args\":{\"city\":\"SF\",\"unit\":\"c\"}") != std::string::npos,
              "MessageBlock dictsort orders tool args alphabetically");
        check(exact_s.size() == 1 && exact_s[0] == "<|content_model_end_sampling|>",
              "MessageBlock stop token");

        ChatPromptOptions off_opts;
        off_opts.has_enable_thinking = true;
        off_opts.enable_thinking = false;
        check(render_chat_prompt_exact(DialectKind::MessageBlock, mbctx, mbmsgs, off_opts, used, exact_p, exact_s, err) && used,
              "MessageBlock enable_thinking=false renders");
        check(exact_p.find("Thinking effort level: 0<|end_message|>") != std::string::npos,
              "MessageBlock enable_thinking=false -> 0");

        // Omitted reasoning_effort (defaults to numeric 0.9 via Jinja `| float`) and explicit numeric string "0.5".
        ChatPromptOptions def_opts;
        check(render_chat_prompt_exact(DialectKind::MessageBlock, mbctx, mbmsgs, def_opts, used, exact_p, exact_s, err) && used,
              "MessageBlock omitted reasoning_effort renders via | float");
        check(exact_p.find("Thinking effort level: 0.9<|end_message|>") != std::string::npos,
              "MessageBlock omitted reasoning_effort -> 0.9");

        ChatPromptOptions num_opts;
        num_opts.reasoning_effort = "0.5";
        check(render_chat_prompt_exact(DialectKind::MessageBlock, mbctx, mbmsgs, num_opts, used, exact_p, exact_s, err) && used,
              "MessageBlock numeric reasoning_effort=0.5 renders via | float");
        check(exact_p.find("Thinking effort level: 0.5<|end_message|>") != std::string::npos,
              "MessageBlock numeric reasoning_effort=0.5 -> 0.5");
    }

    // 3. Jinja2 binary tests (`is sameas false`, `is not sameas false`, `is sameas(false)`) used by Muse-Glimmer-1.5 chat_template.jinja
    TemplateContext sctx;
    sctx.chat_template =
        "{%- set flags = namespace(t=false, f=false) -%}"
        "{%- for m in tools -%}"
        "{%- set d = (m.function if m.function is defined else m).defer_loading -%}"
        "{%- set flags.t = flags.t or d is not sameas false -%}"
        "{%- set flags.f = flags.f or d is sameas false -%}"
        "{%- endfor -%}"
        "t={{ flags.t }},f={{ flags.f }},zero={{ 0 is sameas false }},none={{ none is not sameas false }},paren={{ false is sameas(false) }},rep={{ '<|x|>' | replace('<|', '< |') }},us={{ ['b', 'A', 'a', 'b'] | unique(case_sensitive=true) | sort(case_sensitive=true) | join(',') }},fmt={{ '<{}:{name}>'.format('hy', name='os') }},js={{ 'ok' | tojson(ensure_ascii=False) }}";
    moengine::Json smsgs, stools;
    check(moengine::parse_json(R"([{"role":"user","content":"hi"}])", smsgs, jerr), "parse sameas test messages");
    check(moengine::parse_json(
              R"([
                {"type":"function","function":{"name":"a","defer_loading":false}},
                {"type":"function","function":{"name":"b"}}
              ])",
              stools, jerr),
          "parse sameas test tools");
    ChatPromptOptions sopts;
    sopts.tools = &stools;
    err.clear();
    check(render_chat_prompt_exact(DialectKind::AddressedAtem, sctx, smsgs, sopts, used, prompt, stops, err) && used,
          "minja renders binary `is sameas` / `is not sameas` tests");
    check(prompt == "t=True,f=True,zero=False,none=True,paren=True,rep=< |x|>,us=A,a,b,fmt=<hy:os>,js=\"ok\"",
          "sameas, replace, unique/sort(case_sensitive=true), str.format, and tojson(ensure_ascii=False) work");

    // 4. Issue #2 regressions: Muse Glimmer template compatibility
    //    (flat tool_calls, namespace tools, reasoning_effort=none/off -> low, subset tool_call_id naming,
    //     missing content key, response_format forwarding, chat_template_kwargs forwarding)
    {
        TemplateContext gctx;
        gctx.chat_template =
            "{{ bos_token }}"
            "effort={{ reasoning_effort }};"
            "cutoff={{ cutoff_date }};"
            "{% if response_format is defined and response_format.type == 'json_schema' %}rf={{ response_format.json_schema.schema | tojson }};{% endif %}"
            "{% if tools %}{% for t in tools %}{% if t.type == 'namespace' %}ns={{ t.name }}:{% for m in t.tools %}{{ m.function.name }},{% endfor %}{% else %}fn={{ t.function.name }};{% endif %}{% endfor %}{% endif %}"
            "{% for m in messages %}"
            "{% if m.role == 'assistant' and m.tool_calls %}{% for tc in m.tool_calls %}call={{ tc.function.name }}({{ tc.function.arguments.x }});{% endfor %}{% endif %}"
            "{% if m.role == 'tool' %}tool={{ m.name }}:{{ m.content }};{% endif %}"
            "{% if m.role == 'user' %}u={{ m['content'] }};{% endif %}"
            "{% endfor %}";

        moengine::Json gmsgs, gtools, grf, gctk;
        check(moengine::parse_json(
                  R"([
                    {"role":"user"},
                    {"role":"assistant","tool_calls":[
                        {"id":"c1","name":"fn_a","arguments":"{\"x\":1}"},
                        {"id":"c2","name":"fn_b","arguments":"{\"x\":2}"}
                    ]},
                    {"role":"tool","tool_call_id":"c2","content":"res_b"}
                  ])",
                  gmsgs, jerr),
              "parse Glimmer regression messages");
        check(moengine::parse_json(
                  R"([{"type":"namespace","name":"fs","tools":[{"name":"read","parameters":{"type":"object"}}]}])",
                  gtools, jerr),
              "parse Glimmer namespace tools");
        check(moengine::parse_json(
                  R"({"type":"json_schema","json_schema":{"name":"out","schema":{"type":"object","properties":{"ok":{"type":"boolean"}}}}})",
                  grf, jerr),
              "parse Glimmer response_format");
        check(moengine::parse_json(
                  R"({"enable_thinking":false,"cutoff_date":"2026-06-01"})",
                  gctk, jerr),
              "parse Glimmer chat_template_kwargs");

        ChatPromptOptions gopts;
        gopts.tools = &gtools;
        gopts.response_format = &grf;
        gopts.chat_template_kwargs = &gctk;
        err.clear();
        check(render_chat_prompt_exact(DialectKind::AddressedAtem, gctx, gmsgs, gopts, used, prompt, stops, err) && used,
              "Glimmer regression template renders cleanly");
        check(prompt.find("effort=low;") != std::string::npos, "chat_template_kwargs enable_thinking=false maps to effort=low");
        check(prompt.find("cutoff=2026-06-01;") != std::string::npos, "chat_template_kwargs overrides cutoff_date");
        check(prompt.find("rf={\"type\":\"object\"") != std::string::npos ||
                  prompt.find("rf={\"properties\"") != std::string::npos,
              "response_format json_schema forwarded into Jinja ctx");
        check(prompt.find("ns=fs:read,") != std::string::npos, "namespace tool preserved without function re-wrap");
        check(prompt.find("call=fn_a(1);call=fn_b(2);") != std::string::npos, "flat tool_calls wrapped to tc.function");
        check(prompt.find("tool=fn_b:res_b;") != std::string::npos, "subset tool result resolved by tool_call_id (not positional fn_a)");

        // reasoning_effort="none" and "off" must map to "low", not "xhigh"
        ChatPromptOptions none_opts;
        none_opts.reasoning_effort = "none";
        check(render_chat_prompt_exact(DialectKind::AddressedAtem, gctx, gmsgs, none_opts, used, prompt, stops, err) &&
                  prompt.find("effort=low;") != std::string::npos,
              "AddressedAtem reasoning_effort=none maps to low");

        // Invalid non-string/non-array/non-null content rejected with 400 error
        moengine::Json bad_msgs;
        check(moengine::parse_json(R"([{"role":"user","content":123}])", bad_msgs, jerr), "parse invalid content msg");
        check(!render_chat_prompt_exact(DialectKind::AddressedAtem, gctx, bad_msgs, ChatPromptOptions{}, used, prompt, stops, err),
              "invalid numeric message.content rejected cleanly");
    }
}

void test_qwen4_protocol() {
    moengine::Json msgs, tools;
    std::string jerr;
    check(moengine::parse_json(
              R"([
                {"role":"developer","content":"Be brief."},
                {"role":"user","content":"Add 2 and 3"},
                {"role":"assistant","reasoning":"easy","content":" Calling tool ","tool_calls":[
                    {"id":"call_a","type":"function","function":{"name":"add","arguments":"{\"a\":2,\"b\":3}"}},
                    {"id":"call_b","type":"function","function":{"name":"noop","arguments":"{}"}}
                ]},
                {"role":"tool","tool_call_id":"call_b","content":"ok"},
                {"role":"tool","tool_call_id":"call_a","content":"5"}
              ])",
              msgs, jerr),
          "parse Qwen4 protocol messages");
    check(moengine::parse_json(
              R"([{"type":"function","function":{"name":"add","parameters":{"type":"object"}}}])",
              tools, jerr),
          "parse Qwen4 tools");

    ChatPromptOptions opts;
    opts.tools = &tools;
    opts.reasoning_effort = "low";
    std::string prompt, err;
    std::vector<std::string> stops;
    check(render_qwen4_protocol(msgs, opts, prompt, stops, err), "render_qwen4_protocol succeeds");
    check(prompt.find("<|im_start|>system\nReasoning effort is set to low.\n\n# Tools\n") == 0,
          "Qwen4 prepends effort system turn + tools block");
    check(prompt.find("<|im_start|>system\nBe brief.<|im_end|>\n") != std::string::npos,
          "Qwen4 maps developer role to system");
    check(prompt.find("<think>easy</think>Calling tool<tool_call>\n<function=add>\n<parameter=a>\n2\n</parameter>\n<parameter=b>\n3\n</parameter>\n</function>\n</tool_call>") != std::string::npos,
          "Qwen4 trims assistant content and emits exact XML tool call");
    const size_t pos_5 = prompt.find("<|im_start|>tool\n5\n<|im_end|>\n");
    const size_t pos_ok = prompt.find("<|im_start|>tool\nok\n<|im_end|>\n");
    check(pos_5 != std::string::npos && pos_ok != std::string::npos && pos_5 < pos_ok,
          "Qwen4 reorders parallel tool results by tool_call_id");
    const std::string kGenPfx = "<|im_start|>assistant\n<think>";
    check(prompt.size() >= kGenPfx.size() && prompt.substr(prompt.size() - kGenPfx.size()) == kGenPfx,
          "Qwen4 ends with compact <think> generation prefix");

    // Off mode emits tight <think></think>
    ChatPromptOptions off_opts;
    off_opts.has_enable_thinking = true;
    off_opts.enable_thinking = false;
    check(render_qwen4_protocol(msgs, off_opts, prompt, stops, err), "render_qwen4_protocol off succeeds");
    check(prompt.find("<|im_start|>assistant\n<think></think>") != std::string::npos,
          "Qwen4 off mode prefills tight <think></think>");

    // Conflicting thinking controls fail with 400-style error
    ChatPromptOptions conflict_opts;
    conflict_opts.has_enable_thinking = false;
    conflict_opts.has_enable_thinking = true;
    conflict_opts.enable_thinking = false;
    conflict_opts.reasoning_effort = "high";
    check(!render_qwen4_protocol(msgs, conflict_opts, prompt, stops, err),
          "Qwen4 rejects conflicting enable_thinking=false + reasoning_effort=high");
}

void test_ssrf_and_multimodal() {
    check(!is_public_ip_literal("127.0.0.1"), "SSRF blocks IPv4 loopback");
    check(!is_public_ip_literal("10.0.0.1"), "SSRF blocks RFC1918 10/8");
    check(!is_public_ip_literal("172.16.5.1"), "SSRF blocks RFC1918 172.16/12");
    check(!is_public_ip_literal("192.168.1.1"), "SSRF blocks RFC1918 192.168/16");
    check(!is_public_ip_literal("169.254.169.254"), "SSRF blocks cloud metadata 169.254/16");
    check(!is_public_ip_literal("100.64.0.1"), "SSRF blocks CGNAT 100.64/10");
    check(!is_public_ip_literal("::1"), "SSRF blocks IPv6 loopback");
    check(!is_public_ip_literal("fc00::1"), "SSRF blocks IPv6 ULA");
    check(!is_public_ip_literal("fe80::1"), "SSRF blocks IPv6 link-local");
    check(!is_public_ip_literal("::ffff:127.0.0.1"), "SSRF blocks IPv4-mapped loopback");
    check(is_public_ip_literal("8.8.8.8"), "SSRF allows public IPv4");
    check(is_public_ip_literal("2606:4700:4700::1111"), "SSRF allows public IPv6");

    DecodedAttachment att;
    std::string err;
    check(!fetch_remote_image("http://127.0.0.1:8080/secret.png", att, err) && err.find("SSRF") != std::string::npos,
          "fetch_remote_image blocks 127.0.0.1");
    check(!fetch_remote_image("http://169.254.169.254/latest/meta-data", att, err) && err.find("SSRF") != std::string::npos,
          "fetch_remote_image blocks cloud metadata endpoint");
    check(!fetch_remote_image("http://localhost/img.png", att, err) && err.find("SSRF") != std::string::npos,
          "fetch_remote_image blocks localhost");
}

void test_gdsf_arbitrator() {
    GlobalMemoryArbitrator arb(15.0);
    arb.set_model_spec(ArbitratorModelSpec{"high_prio", 100.0, 3600.0, 2000.0});
    arb.set_model_spec(ArbitratorModelSpec{"low_prio", 10.0, 3600.0, 2000.0});
    arb.rates().observe("high_prio", 8192, 4000.0);
    check(std::fabs(arb.rates().estimate_tps("high_prio", 8192, 1000.0) - 2048.0) < 1e-6,
          "PrefillRateTracker EMA observes bucketed prefill tok/s");

    const double now = 1000.0;
    const int64_t GiB = 1024ll * 1024ll * 1024ll;
    std::vector<ResidentObject> objs = {
        ResidentObject{"kv_high", "high_prio", ObjectKind::KvRam, "node0", 2 * GiB, now - 60.0, false, 32768, 12000.0},
        ResidentObject{"w_high", "high_prio", ObjectKind::WeightRamSlab, "node0", 4 * GiB, now - 60.0},
        ResidentObject{"w_low", "low_prio", ObjectKind::WeightRamSlab, "node0", 4 * GiB, now - 60.0},
    };
    const auto actions = arb.plan_evictions(objs, 5 * GiB, now, false);
    check(actions.size() == 2 && actions[0].obj.obj_id == "w_low" && actions[1].obj.obj_id == "w_high" &&
              actions[0].op == EvictionOp::DropWeightSlab,
          "GDSF evicts low-priority weight slab first, then high-priority weight slab, preserving KV cache");

    // KV_RAM spills to peer RAM over TB5/LAN before permanent eviction
    std::vector<ResidentObject> kv_only = {
        ResidentObject{"kv_low", "low_prio", ObjectKind::KvRam, "node0", 2 * GiB, now - 120.0, false, 4096, 1000.0},
    };
    std::map<std::string, std::pair<std::string, int64_t>> peers = {{"node0", {"node1", 8 * GiB}}};
    const auto spill = arb.plan_evictions(kv_only, 1 * GiB, now, false, peers);
    check(spill.size() == 1 && spill[0].op == EvictionOp::SpillKvToPeerRam && spill[0].target_node_id == "node1",
          "GDSF spills KV_RAM to peer RAM before permanent eviction (zero SSD writes)");
}

void test_config_priority_parse() {
    ServeConfig cfg;
    std::string err;
    const std::string js = R"({
        "version": 2,
        "models": [
            {"model": "/tmp/m1", "name": "m1", "priority": 90, "decay_tau_s": 1800},
            {"model": "/tmp/m2", "name": "m2", "priority": 15}
        ]
    })";
    check(parse_serve_config_json(js, "", cfg, err) && cfg.models.size() == 2 &&
              cfg.models[0].priority == 90.0 && cfg.models[0].decay_tau_s == 1800.0 &&
              cfg.models[1].priority == 15.0,
          "parse_serve_config_json parses priority and decay_tau_s");
}

void test_audit_hardening_regressions() {
    // #288: Nonexistent relative filesystem paths resolve against config base_dir.
    {
        ServeConfig cfg;
        std::string err;
        const std::string js = R"({
            "version": 2,
            "server": {"download-dir": "cache", "api-key-file": "missing-key.txt"},
            "models": [{"model": "/tmp/model"}]
        })";
        check(parse_serve_config_json(js, "/tmp/moengine-base-dir", cfg, err) &&
                  cfg.download_dir == "/tmp/moengine-base-dir/cache" &&
                  cfg.api_key_file == "/tmp/moengine-base-dir/missing-key.txt",
              "#288 config-relative paths resolve even when nonexistent");
    }
    // #289: Out-of-range integer config fields rejected before narrowing.
    {
        ServeConfig cfg;
        std::string err;
        const std::string bad = R"({
            "version": 2,
            "server": {"max-queued": 2147483648, "startup-timeout-ms": 2147483648},
            "models": [{"model": "/tmp/model"}]
        })";
        check(!parse_serve_config_json(bad, "", cfg, err), "#289 rejects INT_MAX+1 max-queued/startup-timeout-ms");
    }
    // #290: Empty Host, non-HTTP origins, and CR/LF origins rejected.
    {
        SecurityPolicy pol;
        std::string err;
        check(build_security_policy("127.0.0.1", "", {}, {"*"}, pol, err), "build wildcard policy");
        check(!host_allowed("", pol), "#290 rejects empty Host");
        check(!origin_allowed("file://evil", "127.0.0.1:8080", pol), "#290 rejects file:// origin");
        check(!origin_allowed("chrome-extension://evil", "127.0.0.1:8080", pol), "#290 rejects chrome-extension:// origin");
        check(!origin_allowed("https://evil.com\r\nX-Injected: 1", "127.0.0.1:8080", pol), "#290 rejects CR/LF origin");
    }
    // #306: Hub revision path traversal rejected.
    {
        ModelReference ref;
        std::string err;
        check(!parse_model_reference("owner/repo@/tmp/outside", "hf", "", ref, err), "#306 rejects absolute revision");
        check(!parse_model_reference("owner/repo@../escape", "hf", "", ref, err), "#306 rejects parent-escape revision");
        check(parse_model_reference("owner/repo@main", "hf", "", ref, err) && ref.revision == "main",
              "#306 accepts valid revision");
    }
    // #309: Comprehensive non-public IPv4/IPv6 filtering.
    {
        check(!is_public_ip_literal("192.0.2.1"), "#309 rejects TEST-NET-1");
        check(!is_public_ip_literal("::127.0.0.1"), "#309 rejects IPv4-compatible IPv6");
        check(!is_public_ip_literal("64:ff9b::7f00:1"), "#309 rejects NAT64 IPv6");
        check(!is_public_ip_literal("2001:db8::1"), "#309 rejects documentation IPv6");
        check(is_public_ip_literal("8.8.8.8"), "#309 allows public IPv4");
    }
    // #312 & #327: RegexToGbnf depth/expansion caps and logit-bias validation.
    {
        std::string wire, err;
        std::string deep = std::string(100, '(') + "a" + std::string(100, ')');
        moengine::Json body = moengine::Json::make_object({{"guided_regex", moengine::Json::make_string(deep)}});
        check(!build_grammar_wire(body, true, wire, err), "#312 rejects deep guided_regex nesting");

        moengine::Json bomb = moengine::Json::make_object({{"guided_regex", moengine::Json::make_string("((a{512}){512})")}});
        check(!build_grammar_wire(bomb, true, wire, err), "#312 rejects nested quantifier OOM bomb");

        moengine::Json lb_bad = moengine::Json::make_object({{"99999999999999999999999", moengine::Json::make_float(1.0)}});
        check(!build_logit_bias_wire(lb_bad, wire, err), "#327 rejects overflowing logit_bias token id");
        moengine::Json lb_sign = moengine::Json::make_object({{"+1", moengine::Json::make_float(1.0)}});
        check(!build_logit_bias_wire(lb_sign, wire, err), "#327 rejects signed logit_bias token id");
    }
    // #321 & #322: Remote URL authority/port parsing and PNG dimension cap.
    {
        DecodedAttachment att;
        std::string err;
        check(!fetch_remote_image("https://example.com:99999/a.png", att, err), "#321 rejects out-of-range port");
        check(!fetch_remote_image("https://example.com:80abc/a.png", att, err), "#321 rejects trailing junk port");
        // 10000x10000 PNG IHDR header (base64 of 24-byte PNG header with w=10000, h=10000)
        // 89 50 4E 47 0D 0A 1A 0A | 00 00 00 0D | 49 48 44 52 | 00 00 27 10 | 00 00 27 10
        const std::string bomb_uri = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAJxAAACcQ";
        check(!parse_data_uri(bomb_uri, att, err), "#322 rejects 10000x10000 PNG decompression bomb");
    }
}

}  // namespace

int main() {
    test_minja_jinja_templates();
    test_qwen4_protocol();
    test_ssrf_and_multimodal();
    test_gdsf_arbitrator();
    test_config_priority_parse();
    test_audit_hardening_regressions();
    std::printf("serve_cpp_stage7_test: %d failures\n", g_fail);
    return g_fail ? 1 : 0;
}
