import { describe, expect, it } from "vitest";
import { fileToolPreview, toolArgumentPreview } from "./fileToolPreview";

function preview(name: string, args: string) {
  return toolArgumentPreview(name, args).text;
}

const command = `cat > a.py <<'PY'
    print("Я", "\\n")
PY`;

describe("live tool arguments", () => {
  it.each(["bash", "shell"])("decodes every JSON prefix of a heredoc for %s", name => {
    const encoded = JSON.stringify(command).slice(1, -1).replace("Я", "\\u042f");
    const header = '{"options":{"command":"nested"},"timeout":10,"command":"';
    let previous = "";
    for (let n = 0; n <= encoded.length; n++) {
      const live = preview(name, header + encoded.slice(0, n));
      expect(command.startsWith(live)).toBe(true);
      expect(live.startsWith(previous)).toBe(true);
      previous = live;
    }
    expect(previous).toBe(command);
    expect(preview(name, header + encoded + '","background":false}')).toBe(command);
  });

  it("waits for split escapes, including a surrogate pair, without decoding twice", () => {
    const args = String.raw`{"new_text":"C:\\Users\\u1234`;
    expect(preview("edit_file", args + "\\")).toBe(String.raw`C:\Users\u1234`);
    expect(preview("edit_file", args + "\\ud83d\\ud")).toBe(String.raw`C:\Users\u1234`);
    expect(preview("edit_file", args + "\\ud83d\\ude80")).toBe(String.raw`C:\Users\u1234🚀`);
    expect(preview("write_file", String.raw`{"path":"a.cpp","content":"int main() {\n  puts(\"hi`))
      .toBe('int main() {\n  puts("hi');
  });

  it.each([["bash", "command"], ["write_file", "content"], ["edit_file", "new_text"]])(
    "reads literal Qwen and Gemma strings for %s", (tool, field) => {
      const qwen = "\n<parameter=path>\na.py\n</parameter>\n<parameter=" + field + ">\n";
      const gemma = "{path:<|\"|>a.py<|\"|>," + field + ":<|\"|>";
      const code = command + '\necho "</parameter>, { }"';
      expect(preview(tool, qwen + code)).toBe(code);
      expect(preview(tool, qwen + code + "\n</param")).toBe(code);
      expect(preview(tool, qwen + code + "\n\n</parameter>\n</function>")).toBe(code + "\n");
      expect(preview(tool, gemma + code + '<|"')).toBe(code);
      expect(preview(tool, gemma + code + '<|"|>}')).toBe(code);
    },
  );

  it("keeps the source-only preview empty until its field arrives", () => {
    expect(fileToolPreview("shell", '{"content":"anything')).toBeNull();
    expect(fileToolPreview("write_file", String.raw`{"path":"a\u12`)).toBeNull();
    expect(fileToolPreview("bash", "<parameter=command")).toBeNull();
    expect(fileToolPreview("bash", '{"cmd":"pwd')).toBe("pwd");
    expect(fileToolPreview("bash", '{"query":"cat > game.cpp')).toBe("cat > game.cpp");
  });

  it("shows arbitrary fields, nested arguments, and unrecognized wire formats", () => {
    expect(preview("custom_lookup", String.raw`{"filters":[{"query":"a,b"}],"needle":"Я\n  x`))
      .toBe('filters: [{"query":"a,b"}]\nneedle: Я\n  x');
    expect(preview("custom_lookup", "<parameter=q>\nfirst\n</parameter>\n<parameter=next>\n  last"))
      .toBe("q: first\nnext:   last");
    expect(preview("custom_lookup", "opaque\n  bytes")).toBe("opaque\n  bytes");
  });
});
