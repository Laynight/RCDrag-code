"""Original Fabric rectangle controls plus an optional single-point overlay."""
from pathlib import Path
from .editor import EDITOR_HTML, build_editor_head as original_head


def build_editor_head():
    head = original_head()
    marker = '      const payload = {\n        image: imgInstance,'
    if marker not in head:
        raise RuntimeError('Unexpected bundled editor version.')
    head = head.replace(marker, '''      window.__rcdragPoint?.observeImage(imgInstance);
      const payload = {
        point_edit: window.__rcdragPoint?.payload() || null,
        image: imgInstance,''', 1)
    extension = Path(__file__).with_name('point_editor_extension.js').read_text(encoding='utf-8')
    return head + '\n<script>\n' + extension + '\n</script>'
