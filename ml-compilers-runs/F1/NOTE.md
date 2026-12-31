# F1 — Disk cache and specialization
Used the P11 add kernel with the native JIT binder (create_function_from_signature), JITFunction._pack_args, ASTSource and triton.compiler.compile with an explicit sm_80 target. Aligned pointer stand-ins supply only dtype and data_ptr(); no device, JIT in-memory cache or launch was involved.
Fresh disk cache, five requests: first miss → identical hit → BLOCK_SIZE 1024 to 512 miss → n 98432 to 98433 at block 512 miss → new-process original hit.
The binder drops only n's divisibility marker on the fourth request. The two stdout files list all actual base32 directory names and files for each request; the three miss variants include all cached text artifacts.
Matches P11's disk-cache behavior and file list; directory names differ from the post's build. This does not measure its device-local JIT cache.
