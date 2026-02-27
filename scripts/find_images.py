# Search for Open Images data in common FiftyOne locations

from pathlib import Path
import os

search_paths = [
    Path.home() / 'fiftyone',
    Path(r'D:\Projects-hp_victus\door-detection\datasets\cache'),
    Path(r'D:\Projects-hp_victus\door-detection\datasets'),
    Path(r'C:\Users\Akrima-HPVictus\fiftyone'),
]

print('Searching for downloaded Open Images data...\n')

for base in search_paths:
    if not base.exists():
        print(f'  [NOT FOUND] {base}')
        continue
    
    print(f'  [EXISTS] {base}')
    # List top-level contents
    for item in sorted(base.iterdir()):
        size_info = ''
        if item.is_dir():
            # Count files in directory
            file_count = sum(1 for _ in item.rglob('*') if _.is_file())
            size_info = f'({file_count} files)'
        else:
            size_mb = item.stat().st_size / (1024*1024)
            size_info = f'({size_mb:.1f} MB)'
        print(f"    {'[DIR]' if item.is_dir() else '[FILE]'} {item.name} {size_info}")
    print()

# Also search for any .jpg files
print('\\nSearching for .jpg files in fiftyone directory...')
fo_dir = Path.home() / 'fiftyone'
if fo_dir.exists():
    jpgs = list(fo_dir.rglob('*.jpg'))[:5]
    if jpgs:
        print(f"  Found {len(list(fo_dir.rglob('*.jpg')))} jpg files")
        print(f'  Example: {jpgs[0]}')
        print(f'  Image parent dir: {jpgs[0].parent}')
    else:
        print('  No .jpg files found in fiftyone directory')
