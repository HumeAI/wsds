"""Compatibility names for the `pupyarrow` package, which used to live here.

`wsds.pupyarrow.pupyarrow`, `wsds.pupyarrow.file_reader` and `wsds.pupyarrow.block_cache` are
the modules `pupyarrow.reader`, `pupyarrow.file_reader` and `pupyarrow.block_cache` themselves
(the same objects, so setting a module attribute through either name has the same effect).
New code should import `pupyarrow` directly.
"""

import sys

from pupyarrow import block_cache, file_reader
from pupyarrow import reader as pupyarrow

sys.modules[__name__ + ".pupyarrow"] = pupyarrow
sys.modules[__name__ + ".file_reader"] = file_reader
sys.modules[__name__ + ".block_cache"] = block_cache
