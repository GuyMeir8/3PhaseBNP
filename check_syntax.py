import ast
import sys

try:
    with open('CodeCopyPastedFromOtherComputer/codefrombgucomputer/plotting_3_phase.py') as f:
        code = f.read()
    ast.parse(code)
    print('Syntax OK')
except SyntaxError as e:
    print(f'SyntaxError at line {e.lineno}: {e.msg}')
    print(f'Text: {e.text}')
    sys.exit(1)
