"""Converte o dump MySQL (narrativas_otimizado) em Parquet, em streaming (uma linha INSERT por vez)."""
import sys
import pyarrow as pa, pyarrow.parquet as pq

SRC, DST = sys.argv[1], sys.argv[2]
COLS = ["ocorrencia", "rup", "sexo", "datanascimento", "datacadastro", "dataalta", "tipoalta", "motivoalta",
        "cid", "especialidade", "motivoatendimento", "queixaprincipal", "historiadoenca", "historiapassada",
        "historiafamiliar", "examefisico", "hipotesediagnosticoprincipal", "planoinicial", "observacoes", "versao"]
PREFIX = "INSERT INTO `narrativas_otimizado` VALUES "
ESC = {"n": "\n", "t": "\t", "r": "\r", "0": "\0", "Z": "\x1a", "b": "\b"}


def parse_values(s, i):
    """Itera tuplas (..),(..); a partir de s[i]."""
    n = len(s)
    while i < n:
        while s[i] in ",; \n":
            i += 1
            if i >= n: return
        assert s[i] == "(", s[i:i + 50]
        i += 1; row = []
        while True:
            c = s[i]
            if c == "'":
                i += 1; buf = []; start = i
                while True:
                    c = s[i]
                    if c == "\\":
                        buf.append(s[start:i]); buf.append(ESC.get(s[i + 1], s[i + 1])); i += 2; start = i
                    elif c == "'":
                        if s[i + 1] == "'":
                            buf.append(s[start:i + 1]); i += 2; start = i
                        else:
                            buf.append(s[start:i]); i += 1; break
                    else:
                        i += 1
                row.append("".join(buf))
            else:
                j = i
                while s[j] not in ",)": j += 1
                tok = s[i:j]; i = j
                row.append(None if tok == "NULL" else tok)
            if s[i] == ",": i += 1; continue
            if s[i] == ")": i += 1; break
        yield row


schema = pa.schema([(c, pa.string()) for c in COLS])
w = pq.ParquetWriter(DST, schema, compression="zstd")
total = 0
with open(SRC, encoding="utf-8", errors="strict") as f:
    for line in f:
        if not line.startswith(PREFIX): continue
        rows = list(parse_values(line, len(PREFIX)))
        assert all(len(r) == len(COLS) for r in rows)
        w.write_table(pa.table({c: [r[k] for r in rows] for k, c in enumerate(COLS)}, schema=schema))
        total += len(rows)
w.close()
print("rows", total)
