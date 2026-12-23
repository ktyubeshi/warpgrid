"""Deterministic code and language inputs shared by CLI and resident benchmarks."""

VALIDATION = {
    "edit_cpp": ("Rewrite this C++ file, changing only the type of the return values from "
                 "int to long. Return only the entire revised source.\n\n" +
                 "".join(f"int offset_{i:02d}(int x) {{ return x * {i+1} - {i*3}; }}\n"
                         for i in range(32))),
    "edit_js": ("Change only the /api/v1/ prefix to /api/v2/ in these routes. "
                "Return the complete updated JavaScript.\n\n" +
                "".join(f"router.get('/api/v1/report/{i}', handlers.load{i});\n"
                        for i in range(46))),
    "ja_sql": "SQLの内部結合と左外部結合の違いを、書店の小さなデータベースを例に、表とクエリで説明してください。",
    "ja_ferry": "霧の朝、最終便の連絡船で古い鍵を拾った郵便配達員の短編小説を日本語で書いてください。",
    "story_clock": "Write a dialogue between a town clock and a crow about the missing hour of spring.",
    "story_cave": "Write a cave explorer's field journal. Start on day four, when the echoes start lying.",
}
