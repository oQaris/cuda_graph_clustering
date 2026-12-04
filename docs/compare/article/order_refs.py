# Упорядочивает \bibitem в sections/references.tex по первому упоминанию \cite в тексте статьи: article.tex читается с
# подстановкой каждого \input на его место (так таблица tab:graphs со ссылками на источники данных стоит там, где она
# в тексте). Неупомянутые источники печатаются в конце и перечисляются в выводе.
#   python docs/compare/article/order_refs.py
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def inline(name):
    # текст файла с подставленными \input{…}; список литературы сам ссылок не содержит и пропускается
    path = os.path.join(HERE, name if name.endswith('.tex') else name + '.tex')
    text = open(path, encoding='utf-8').read()
    text = re.sub(r'(?m)(?<!\\)%.*$', '', text)
    return re.sub(r'\\input\{([^}]*)\}',
                  lambda m: '' if m.group(1).endswith('references') else inline(m.group(1)), text)


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    cited = []
    for group in re.findall(r'\\cite(?:\[[^\]]*\])?\{([^}]*)\}', inline('article.tex')):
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
