"""Substitutos realistas ("hiding in plain sight") para os rótulos da de-identificação.

Rótulos internos -> valor falso consistente dentro do documento:
  [NOME_PACn]  nome do paciente (n = nº de tokens no original, 1..3), sorteado pelo sexo
  [NOME_PROF]  profissional ("Dr. [NOME_PROF]") -> sobrenome
  [NOME_REL]   parente/contato ("filha [NOME_REL]") -> primeiro nome
  [NOME_FULL]  nome completo solto -> nome + sobrenome
  [NOME]       genérico -> primeiro nome
  [LOCAL] [TELEFONE] [ENDEREÇO] [ID] [CPF] [EMAIL]
  [CONSELHO]   número de registro profissional (CRM/COREN/CRN...) -> 5 dígitos
Datas completas (dd/mm/aa[aa]) são deslocadas por paciente (mesmo deslocamento em todas as notas dele),
preservando intervalos, como a PhysioNet faz.
"""
import re, csv, gzip, hashlib, random, datetime as dt
from itertools import accumulate

SURNAMES = """Silva Santos Oliveira Souza Rodrigues Ferreira Alves Pereira Lima Gomes Costa Ribeiro Martins Carvalho Almeida
Lopes Soares Fernandes Vieira Barbosa Rocha Dias Nascimento Andrade Moreira Nunes Marques Machado Mendes Freitas Cardoso
Ramos Gonçalves Santana Teixeira Araújo Moura Correia Pinto Cavalcanti Monteiro Batista Campos Castro Duarte Farias Melo
Reis Siqueira Borges Brandão Cunha Prado Rezende Bueno Camargo Ferraz Fonseca Guimarães Leite Macedo Miranda Nogueira
Pacheco Queiroz Sampaio Tavares Toledo Vasconcelos Xavier Azevedo Bezerra Coelho Damasceno Esteves Figueiredo Garcia
Henrique Jesus Lacerda Magalhães Neves Pires Quintana Rangel Sales Torres Valente Werneck Zanella Bortolotto Kowalski
Wisniewski Schmidt Müller Weber Schneider Kloster Bertoldi Fontana Lazzarotto Mazur Kuchnir Szymanski Nowak Zielinski
Brunetti Colombo Ferrari Romano Ricci Marchi Pellegrini Hoffmann Becker Wagner Krüger Lemos Antunes Brito Domingues
Furtado Godoy Lobo Medeiros Paiva Ribas Sá Severo Tessari Vargas Bittencourt Cordeiro Diniz Mattos Peixoto Rosa Simões
Taborda Vidal Zambon Andreazza Baggio Casagrande Dalla Costa Fabris Gasparin Hartmann Iwasaki Kato Nakamura Tanaka Yamamoto""".split()
CITIES = ["Curitiba", "São José dos Pinhais", "Colombo", "Pinhais", "Araucária", "Almirante Tamandaré", "Fazenda Rio Grande",
          "Campo Largo", "Piraquara", "Campina Grande do Sul", "Quatro Barras", "Rio Branco do Sul", "Lapa", "Ponta Grossa",
          "Londrina", "Maringá", "Cascavel", "Guarapuava", "Paranaguá", "União da Vitória", "Castro", "Telêmaco Borba", "Irati",
          "Rio Negro", "Joinville", "Florianópolis", "Blumenau", "Mafra", "Canoinhas", "Lages", "Itajaí", "Jaraguá do Sul",
          "Toledo", "Foz do Iguaçu", "Apucarana", "Arapongas", "Umuarama", "Campo Mourão", "Palmas", "Pato Branco",
          "Francisco Beltrão", "Prudentópolis", "Imbituva", "Tijucas do Sul", "Mandirituba", "Quitandinha", "Agudos do Sul",
          "Bocaiúva do Sul", "Cerro Azul", "Antonina", "Morretes", "Guaratuba", "Matinhos", "Pontal do Paraná", "São Paulo",
          "Sorocaba"]
BAIRROS_CTBA = ["Abranches", "Água Verde", "Ahú", "Alto Boqueirão", "Alto da Glória", "Alto da XV", "Atuba", "Augusta", "Bacacheri",
    "Bairro Alto", "Barreirinha", "Batel", "Bigorrilho", "Boa Vista", "Bom Retiro", "Boqueirão", "Butiatuvinha", "Cabral", "Cachoeira",
    "Cajuru", "Campina do Siqueira", "Campo Comprido", "Campo de Santana", "Capão da Imbuia", "Capão Raso", "Cascatinha", "Caximba",
    "Centro Cívico", "Cidade Industrial", "Cristo Rei", "Fanny", "Fazendinha", "Ganchinho", "Guabirotuba", "Guaíra", "Hauer",
    "Hugo Lange", "Jardim Botânico", "Jardim das Américas", "Jardim Social", "Juvevê", "Lamenha Pequena", "Lindóia", "Mercês",
    "Mossunguê", "Novo Mundo", "Orleans", "Parolin", "Pilarzinho", "Pinheirinho", "Portão", "Prado Velho", "Rebouças", "Riviera",
    "Santa Cândida", "Santa Felicidade", "Santa Quitéria", "Santo Inácio", "São Braz", "São Francisco", "São João", "São Lourenço",
    "São Miguel", "Seminário", "Sítio Cercado", "Taboão", "Tarumã", "Tatuquara", "Tingui", "Uberaba", "Umbará", "Vila Izabel",
    "Vista Alegre", "Xaxim", "Centro"]
STREETS = ["Rua das Flores", "Rua XV de Novembro", "Avenida Brasil", "Rua das Acácias", "Rua dos Pinheiros", "Avenida das Torres",
           "Rua Marechal Deodoro", "Rua Sete de Setembro", "Rua Tiradentes", "Rua São Francisco", "Rua das Palmeiras",
           "Avenida Paraná", "Rua Santa Catarina", "Rua do Rosário", "Rua Barão do Rio Branco", "Rua Dom Pedro II",
           "Avenida Iguaçu", "Rua Carlos Gomes", "Rua José Bonifácio", "Rua Rui Barbosa", "Rua dos Ipês", "Rua Bela Vista"]


ACCENT = {n.lower().translate(str.maketrans("áâãàéêíóôõúç", "aaaaeeiooouc")): n for n in """João José Antônio Patrícia Lúcia Márcia Sônia
Fábio Vitória Mônica Cláudia Flávia Fátima Jéssica Débora Bárbara Letícia Luíza Luís Vinícius Sérgio Rogério Márcio Júlio
Júlia Cecília Inês Simão Sebastião Estêvão Valéria Vânia Rosângela Ângela Célia Lígia Natália Aurélio Otávio Caetano
Conceição Glória Glória Irene Tânia Sílvia Zilá Heloísa Antônia Mário Lúcio Cícero Plínio Rubén Sueli Aparecida Nilsa
André Andréia Mirian Jônatas Ênio Íris Ivânia Gisélia Lázaro Álvaro Benedito Severino Raimundo Luciano""".split()}


def h64(s):
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")


class Surrogates:
    def __init__(self, nomes_csv_gz, top_per_sex=2500):
        by = {"F": [], "M": []}
        with gzip.open(nomes_csv_gz, "rt", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                c = row["classification"]
                if c in by and len(row["first_name"]) >= 3:
                    by[c].append((int(row["frequency_total"] or 0), row["first_name"].capitalize()))
        self.first = {}
        for c, lst in by.items():
            lst = sorted(lst, reverse=True)[:top_per_sex]
            self.first[c] = ([n for _, n in lst], list(accumulate(w for w, _ in lst)))

    # ---------------------------------------------------------------- sorteios
    def first_name(self, rng, sex=None):
        sex = sex if sex in ("F", "M") else rng.choice("FM")
        names, cw = self.first[sex]
        n = rng.choices(names, cum_weights=cw)[0]
        return ACCENT.get(n.lower(), n)

    @staticmethod
    def surname(rng):
        return rng.choice(SURNAMES)

    @staticmethod
    def shift_days(patient_key):
        r = random.Random(h64("shift:" + str(patient_key)))
        d = r.randint(30, 730)
        return d if r.random() < 0.5 else -d

    # ---------------------------------------------------------------- caixa: acompanha a linha onde o rótulo está
    @staticmethod
    def _is_upper_ctx(text, pos):
        a = text.rfind("\n", 0, pos) + 1; b = text.find("\n", pos); b = len(text) if b < 0 else b
        line = re.sub(r"\[[A-ZÇÃÉ_0-9]+\]", "", text[a:b])
        L = [c for c in line if c.isalpha()]
        if len(L) < 6:  # linha quase sem texto além dos rótulos: decide pela caixa do documento
            body = text.split("\n", 1)[1] if text.startswith(("Especialidade:", "Atendimento:", "CID:", "Paciente:")) and "\n" in text else text
            L = [c for c in re.sub(r"\[[A-ZÇÃÉ_0-9]+\]", "", body) if c.isalpha()]
        return len(L) >= 3 and sum(c.isupper() for c in L) / len(L) > 0.7

    # ---------------------------------------------------------------- datas
    RE_DATE = re.compile(r"(?<![\d/])(\d{1,2})([/.-])(\d{1,2})\2((?:19|20)?\d{2})(?![\d/])")

    def shift_dates(self, text, patient_key, rng):
        delta = dt.timedelta(days=self.shift_days(patient_key))
        def rep(m):
            d, sep, mo, y = int(m.group(1)), m.group(2), int(m.group(3)), m.group(4)
            yy = int(y) if len(y) == 4 else (2000 + int(y) if int(y) <= 30 else 1900 + int(y))
            try:
                nd = dt.date(yy, mo, d) + delta
            except ValueError:  # data inválida no original: sorteia uma plausível
                nd = dt.date(rng.randint(2013, 2018), rng.randint(1, 12), rng.randint(1, 28))
            ys = f"{nd.year:04d}" if len(y) == 4 else f"{nd.year % 100:02d}"
            dd = f"{nd.day:02d}" if len(m.group(1)) == 2 else str(nd.day)
            mm = f"{nd.month:02d}" if len(m.group(3)) == 2 else str(nd.month)
            return f"{dd}{sep}{mm}{sep}{ys}"
        return self.RE_DATE.sub(rep, text)

    # ---------------------------------------------------------------- aplicação
    RE_FEM = re.compile(r"\b(filha|esposa|m[ãa]e|irm[ãa]|neta|tia|av[óo]|sra|senhora|dona|sobrinha|cuidadora|nora|dra|doutora|enfermeira|t[ée]cnica|acompanhante feminina)\.?\s*$", re.I)
    RE_MASC = re.compile(r"\b(filho|esposo|marido|pai|irm[ãa]o|neto|tio|av[ôo]|sr|senhor|seu|sobrinho|cuidador|genro|dr|doutor|enfermeiro|t[ée]cnico)\.?\s*$", re.I)

    def _ctx_sex(self, text, pos):
        before = text[max(0, pos - 25):pos]
        return "F" if self.RE_FEM.search(before) else "M" if self.RE_MASC.search(before) else None

    RE_TAG = re.compile(r"\[(NOME_PAC[123]|NOME_PROF|NOME_REL|NOME_FULL|NOME|BAIRRO|LOCAL|TELEFONE|ENDEREÇO|ID|CPF|EMAIL|DATA|CONSELHO)\]")

    def apply(self, text, doc_key, patient_key=None, sex=None, shift_dates=True):
        rng = random.Random(h64("doc:" + str(doc_key)))
        pac = (self.first_name(rng, sex), self.surname(rng), self.surname(rng))
        def rep(m):
            tag = m.group(1)
            if tag.startswith("NOME_PAC"):
                n = int(tag[-1]); v = " ".join(pac[:n]) if n < 3 else f"{pac[0]} {pac[1]} {pac[2]}"
            elif tag == "NOME_PROF": v = self.surname(rng) if rng.random() < 0.6 else self.first_name(rng, self._ctx_sex(text, m.start()))
            elif tag in ("NOME_REL", "NOME"): v = self.first_name(rng, self._ctx_sex(text, m.start()))
            elif tag == "NOME_FULL": v = f"{self.first_name(rng)} {self.surname(rng)}"
            elif tag == "LOCAL": v = rng.choice(CITIES)
            elif tag == "BAIRRO": v = rng.choice(BAIRROS_CTBA)
            elif tag == "TELEFONE": v = f"(41) 9{rng.randint(8000, 9999)}-{rng.randint(0, 9999):04d}"
            elif tag == "ENDEREÇO": v = f"{rng.choice(STREETS)}, {rng.randint(10, 2999)}"
            elif tag == "CPF": v = f"{rng.randint(100, 999)}.{rng.randint(100, 999)}.{rng.randint(100, 999)}-{rng.randint(10, 99)}"
            elif tag == "EMAIL": v = f"{pac[0].lower()}.{pac[1].lower()}{rng.randint(1, 99)}@email.com"
            elif tag == "DATA": v = f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/{rng.randint(2013, 2018)}"
            elif tag == "CONSELHO": v = str(rng.randint(10_000, 49_999))
            else: v = str(rng.randint(10_000_000, 99_999_999))  # ID
            return v.upper() if self._is_upper_ctx(text, m.start()) else v
        out = self.RE_TAG.sub(rep, text)
        if shift_dates and patient_key is not None:
            out = self.shift_dates(out, patient_key, rng)
        return out
