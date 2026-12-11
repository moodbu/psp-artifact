import re
src = open("main.tex").read()
nums = open("numbers.tex").read().rstrip()
src = src.replace("\\input{numbers.tex}",
                  "% ===== generated macros (inlined from numbers.tex) =====\n" + nums)
def repl_sec(m):
    name = m.group(1)
    path = name if name.endswith(".tex") else name + ".tex"
    return f"% ===== {path} =====\n" + open(path).read().rstrip()
src = re.sub(r"\\input\{(sections/[A-Za-z0-9_\-/]+)\}", repl_sec, src)
bbl = open("main.bbl").read().rstrip()
src = re.sub(r"\\bibliographystyle\{[^}]*\}\s*", "", src)
src = re.sub(r"\\bibliography\{[^}]*\}",
             lambda m: "% ===== bibliography (inlined from main.bbl) =====\n" + bbl, src)
open("main_clean.tex", "w").write(src)
print("wrote main_clean.tex", len(src), "bytes")
