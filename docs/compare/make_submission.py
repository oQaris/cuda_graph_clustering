# Пакет файлов английской статьи для системы отправки журнала (Editorial Manager, JORSC). Правила системы: все файлы в
# одной папке, один .tex без \input и без своих макросов, спецсимволы командами TeX, рисунки Fig1, Fig2, ... Имена
# файлов различаются не только расширением, поэтому PDF называется иначе, чем рукопись.
# Скрипт собирает article_en/article.pdf, раскрывает \input, \tabin и макросы статьи и пишет article_en_submission/ и
# одноимённый .zip. Затем он собирает пакет в пустой папке и проверяет, что PDF постранично совпадает с article.pdf, в
# журнале сборки нет ошибок и неразрешённых ссылок, а в рукописи — своих макросов и символов вне ASCII.
# Править нужно исходники в article_en, а не файлы пакета.
#   python docs/compare/make_submission.py
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

from PIL import Image, ImageChops

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'article_en')
OUT = os.path.join(HERE, 'article_en_submission')
CLS = 'JORSC-jnl.cls'
TEX = 'Manuscript.tex'
PDF = 'ReferencePDF.pdf'
# appendix.sty 1.2d (12.2026) задаёт ключ hyperref, которого нет в hyperref из MiKTeX: без определения ключа сборка с
# классом журнала, в том числе самого шаблона, даёт ошибку. На рукопись не влияет, в TeX Live журнала не нужно
HYPERREF_KEY = r'\makeatletter\AddToHook{package/hyperref/after}{\define@key{Hyp}{target-prefix}{}}\makeatother'
BAD_LOG = re.compile(r'^!|^\S+:\d+: |Overfull \\hbox|undefined|multiply defined|Missing character|too large for page', re.M)


def read(path):
    with open(os.path.join(SRC, path), encoding='utf-8') as fh:
        return fh.read()


def strip_comments(text):
    # строка из одного комментария удаляется целиком, комментарий в конце строки — вместе с пробелами перед ним
    lines = []
    for line in text.split('\n'):
        bare = re.sub(r'(?<!\\)%.*', '', line)
        if bare == line:
            lines.append(line)
        elif bare.strip():
            lines.append(bare.rstrip())
    return '\n'.join(lines)


def inline(text):
    # вместо \input и \tabin — содержимое файлов
    def body(m):
        name = m.group(1)
        return inline(strip_comments(read(name if name.endswith('.tex') else name + '.tex')).strip('\n'))
    return re.sub(r'\\(?:input|tabin)\{([^}#]+)\}', body, text)


def group(text, start):
    # содержимое группы {...}, открытой в позиции start, и позиция за ней
    depth, i = 0, start
    while True:
        if text[i] == '\\':
            i += 1
        elif text[i] == '{':
            depth += 1
        elif text[i] == '}':
            depth -= 1
            if depth == 0:
                return text[start + 1:i], i + 1
        i += 1


def take_macros(text):
    # вынимает \newcommand без аргументов; \tabin (с аргументом) уже раскрыт
    macros = {}
    text = re.sub(r'\\makeatletter\\newcommand\{\\tabin\}.*\n', '', text)
    while (m := re.search(r'\\newcommand\{\\([A-Za-z]+)\}(?=\{)', text)):
        macros[m.group(1)], end = group(text, m.end())
        text = text[:m.start()] + text[end:].removeprefix('\n')
    return text, macros


def expand(text, macros):
    # как TeX: пробелы после имени макроса пропускаются, {} после имени — только разделитель
    used = set()

    def value(m):
        name = m.group(1)
        if name not in macros:
            return m.group(0)
        used.add(name)
        return '\0' + expand(macros[name], macros)[0]
    text = re.sub(r'\\([A-Za-z]+)(?:\{\}|(?<=[A-Za-z])[ \t]*\n?[ \t]*(?!\n))?', lambda m: value(m) if m.group(1) in macros
                  else m.group(0), text)
    # \0 стоит на месте макроса: пробел нужен, только если иначе слились бы имя команды слева и буква справа
    text = re.sub(r'(\\[A-Za-z]+)\0+(?=[A-Za-z])', r'\1 ', text)
    return text.replace('\0', ''), used


def build(folder, main, job, out):
    # три прохода pdflatex, вспомогательные файлы — в out; возвращает журнал
    cmd = ['pdflatex', '-interaction=nonstopmode', '-file-line-error', f'-jobname={job}', f'-output-directory={out}',
           HYPERREF_KEY + f'\\input{{{main}}}']
    for _ in range(3):
        subprocess.run(cmd, cwd=folder, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with open(os.path.join(out, job + '.log'), encoding='latin-1') as fh:
        log = fh.read()
    bad = [log[m.start():m.start() + 160].split('\n')[0] for m in BAD_LOG.finditer(log)]
    assert not bad, (main, bad[:10])


def pages(pdf, out, name):
    subprocess.run(['pdftoppm', '-r', '60', '-png', pdf, os.path.join(out, name)], check=True)
    return [Image.open(os.path.join(out, f)).convert('L') for f in sorted(os.listdir(out))
            if f.startswith(name + '-')]


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    text, macros = take_macros(inline(strip_comments(read('article.tex'))))
    text, used = expand(text, macros)
    figures = re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}', text)
    for i, name in enumerate(figures, 1):
        text = text.replace('{' + name + '}', f'{{Fig{i}.pdf}}')
    text = re.sub(r'\n{3,}', '\n\n', text).strip() + '\n'

    assert text.isascii(), sorted({c for c in text if not c.isascii()})
    left = re.findall(r'\\(?:newcommand|def|input|tabin|makeatletter|bibliography)\b', text)
    assert not left, left
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    with open(os.path.join(OUT, TEX), 'w', encoding='ascii', newline='\n') as fh:
        fh.write(text)
    shutil.copy(os.path.join(SRC, CLS), OUT)
    for i, name in enumerate(figures, 1):
        shutil.copy(os.path.join(SRC, name), os.path.join(OUT, f'Fig{i}.pdf'))

    with tempfile.TemporaryDirectory() as tmp:
        clean, aux = os.path.join(tmp, 'clean'), os.path.join(tmp, 'aux')
        shutil.copytree(OUT, clean)
        os.makedirs(aux)
        build(SRC, 'article.tex', 'article', aux)
        build(clean, TEX, 'Manuscript', clean)
        a, b = os.path.join(aux, 'article.pdf'), os.path.join(clean, 'Manuscript.pdf')
        pa, pb = pages(a, aux, 'a'), pages(b, aux, 'b')
        assert len(pa) == len(pb), (len(pa), len(pb))
        diff = [i for i, (x, y) in enumerate(zip(pa, pb), 1) if ImageChops.difference(x, y).getbbox()]
        assert not diff, ('страницы различаются', diff)
        shutil.copy(a, os.path.join(SRC, 'article.pdf'))
        shutil.copy(b, os.path.join(OUT, PDF))
    names = [TEX, CLS] + [f'Fig{i}.pdf' for i in range(1, len(figures) + 1)] + [PDF]
    assert sorted(names) == sorted(os.listdir(OUT))
    with zipfile.ZipFile(OUT + '.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for name in names:
            z.write(os.path.join(OUT, name), name)
    todo = re.findall(r'\[(?:e-mail|Funding|To be)[^]]*', text)
    print(f'{len(pa)} с., макросов раскрыто {len(used)}, не использовано {len(set(macros) - used)}; {OUT}')
    print('осталось заполнить авторам:', len(todo), sorted(set(todo)))


if __name__ == '__main__':
    main()
