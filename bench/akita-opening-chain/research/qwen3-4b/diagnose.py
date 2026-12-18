"""Annotate synchronous shape rejections in a disposable build."""
def diagnose(files):
    for name,source in list(files.items()):
        if '/' in name or not name.endswith('.cu') or b'cudaErrorInvalidValue' not in source:
            continue
        lines=source.splitlines(keepends=True)
        for i,line in enumerate(lines):
            if b'cudaErrorInvalidValue' in line:
                new=f'(fprintf(stderr,"unsupported {name} line {i+1}\\n"), cudaErrorInvalidValue)'
                lines[i]=line.replace(b'cudaErrorInvalidValue',new.encode())
        files[name]=b'#include <cstdio>\n'+b''.join(lines)
