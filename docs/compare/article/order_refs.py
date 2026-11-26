# Упорядочивает \bibitem в sections/references.tex по первому упоминанию \cite в тексте статьи (порядок \input в
# article.tex, затем таблицы). Неупомянутые источники печатаются в конце и перечисляются в выводе.
#   python docs/compare/article/order_refs.py
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ['sections/abstract.tex', 'sections/intro.tex', 'sections/problem.tex', 'sections/bounds.tex',
         'sections/algorithms.tex', 'sections/experiment.tex', 'tables/graphs.tex', 'sections/conclusion.tex']


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    cited = []
    for name in ORDER:
        text = open(os.path.join(HERE, name), encoding='utf-8').read()
        for group in re.findall(r'\\cite\{([^}]*)\}', text):
            for key in group.split(','):
                key = key.strip()
                if key and key not in cited:
                    cited.append(key)
    path = os.path.join(HERE, 'sections', 'references.tex')
    text = open(path, encoding='utf-8').read()
    head, rest = text.split('\\bibitem', 1)
    body, tail = ('\\bibitem' + rest).rsplit('\\end{thebibliography}', 1)
    items = {}
    for chunk in re.split(r'(?=\\bibitem\{)', body):
        chunk = re.sub(r'\n*%[^\n]*\n', '\n', chunk).strip()
        if chunk:
            items[re.match(r'\\bibitem\{([^}]*)\}', chunk).group(1)] = chunk
    missing = [key for key in cited if key not in items]
    if missing:
        raise SystemExit(f'нет \\bibitem для: {missing}')
    unused = [key for key in items if key not in cited]
    ordered = [items[key] for key in cited] + [items[key] for key in unused]
    head = head.rstrip() + '\n\n'
    open(path, 'w', encoding='utf-8').write(head + '\n\n'.join(ordered) + '\n\n\\end{thebibliography}' + tail)
    print(f'источников: {len(ordered)}, без ссылок в тексте: {unused}')


if __name__ == '__main__':
    main()
