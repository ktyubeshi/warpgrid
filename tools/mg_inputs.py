"""Generate matched raw continuations with topic-disjoint folds."""

import json
import random

TOPICS = """a community garden|市民農園
bicycle commuting|自転車通勤
a neighborhood library|地域の図書館
solar panels|太陽光パネル
urban trees|街路樹
a small coffee shop|小さな喫茶店
a summer festival|夏祭り
water conservation|節水
reusable packaging|再利用できる包装
remote work|在宅勤務
a science museum|科学館
cooking with seasonal vegetables|旬の野菜を使った料理
a mountain trail|山の遊歩道
a school orchestra|学校のオーケストラ
high-speed trains|高速鉄道
an outdoor market|青空市場
a public swimming pool|市民プール
a historic bridge|歴史ある橋
a local newspaper|地元の新聞
a new playground|新しい遊び場
weather forecasting|天気予報
a family bakery|家族経営のパン屋
digital photography|デジタル写真
language learning|語学学習
a recycling center|リサイクルセンター
a school cafeteria|学校の食堂
a wildlife sanctuary|野生動物保護区
a youth sports club|少年スポーツクラブ
a community theater|地域の劇場
a coastal town|海辺の町
a shared kitchen|共同キッチン
a free online course|無料オンライン講座
an aquarium|水族館
a history exhibition|歴史展
a weekend workshop|週末のワークショップ
a rooftop garden|屋上庭園
a local radio station|地域のラジオ局
a bus route|バス路線
a public park|公園
a language exchange|言語交流会
a pottery studio|陶芸工房
a nature reserve|自然保護区
a reading group|読書会
a winter trip|冬の旅行
an old railway station|古い鉄道駅
a music festival|音楽祭
a volunteer program|ボランティア活動
a repair shop|修理店
a village school|村の学校
a new apartment building|新しい集合住宅
a weekly newsletter|週刊ニュースレター
an art gallery|美術館
a mobile bookstore|移動書店
an electric car|電気自動車
a local marathon|市民マラソン
a team project|チームプロジェクト
a board game|ボードゲーム
a home office|自宅の仕事部屋
a cooking class|料理教室
a botanical garden|植物園
an astronomy club|天文同好会
a ferry service|フェリー航路
a hiking club|登山サークル
a public lecture|公開講座"""
FRAMES = r"""The first thing I noticed about {} was|{}について最初に気づいたのは、
Here are three common questions about {}.\n\n1.|{}についてよくある質問を三つ紹介します。\n\n1.
In this article we explore {} and explain why|この記事では{}を取り上げ、なぜ
Subject: A question about {}\n\nDear team,\n\nI|件名：{}についての質問\n\n皆様\n\nいつも
When my sister told me about {}, I thought|妹から{}の話を聞いたとき、私は
A beginner's guide to {}\n\n## Introduction\n\n|初心者のための{}入門\n\n## はじめに\n\n
One advantage of {} is|{}の利点の一つは、
We discussed {} yesterday. The main concern was|昨日は{}について話し合いました。主な懸念点は、
Question: What should visitors know about {}?\nAnswer:|質問：{}について訪問者が知っておくべきことは何ですか？\n回答：
The story of {} began on a rainy morning when|{}をめぐる物語は、ある雨の朝、
Our survey on {} revealed two unexpected findings. First,|{}に関する調査で、意外な事実が二つ判明した。第一に、
I used to think {} was simple. Then|以前は{}は簡単だと思っていた。ところが、"""
TASKS = [
    "running_sum",
    "unique_sorted",
    "count_even",
    "reverse_list",
    "flatten_pairs",
    "max_gap",
    "sliding_mean",
    "min_index",
    "remove_duplicates",
    "sort_descending",
    "pairwise_sum",
    "positive_only",
    "count_occurrences",
    "rotate_left",
    "split_chunks",
    "merge_sorted",
    "binary_search",
    "cumulative_product",
    "median_value",
    "first_nonzero",
    "last_negative",
    "second_largest",
    "count_positive",
    "longest_run",
    "normalize_range",
    "absolute_values",
    "odd_indices",
    "zip_pairs",
    "running_max",
    "adjacent_differences",
    "unique_counts",
    "sum_of_squares",
    "move_zeros_last",
    "repeat_each",
    "twice_values",
    "count_inversions",
    "prefix_averages",
    "alternating_sum",
    "filter_primes",
    "longest_increasing_prefix",
    "sum_even_indices",
    "descending_indices",
    "smallest_missing_positive",
    "reverse_pairs",
    "majority_element",
    "count_distinct",
    "sorted_squares",
    "top_three",
    "mean_value",
    "nonzero_indices",
    "clamp_to_unit",
    "min_max",
    "most_frequent",
    "remove_consecutive_duplicates",
    "all_equal",
    "is_palindrome",
    "partition_by_sign",
    "is_sorted",
    "reverse_chunks_of_three",
    "last_three",
    "skip_every_other",
    "floor_values",
    "round_values",
    "count_zero",
]


def prompts():
    rows = []
    rng = random.Random(143)
    for i, (topic, task) in enumerate(zip(TOPICS.splitlines(), TASKS, strict=True)):
        split = "test" if i % 8 == 0 else "dev" if i % 8 == 1 else "train"
        for j, frame in enumerate(FRAMES.splitlines()):
            pair = f"{i:02}-{j:02}"
            for lang, text, name in zip(
                ("en", "ja"),
                frame.replace(r"\n", "\n").split("|"),
                topic.split("|"),
                strict=True,
            ):
                rows.append(
                    {
                        "domain": lang,
                        "group": i,
                        "variant": j,
                        "split": split,
                        "id": lang + pair,
                        "prompt": text.format(name),
                    }
                )
            var = ("values", "nums", "items")[j // 4]
            lang, text = [
                ("python", f"def {task}({var}):\n    "),
                ("javascript", f"function {task}({var}) {{\n  "),
                ("go", f"package main\n\nfunc {task}({var} []int) any {{\n\t"),
                (
                    "cpp",
                    f"#include <vector>\n#include <algorithm>\n\nauto {task}(const std::vector<int>& {var}) {{\n    ",
                ),
            ][j % 4]
            rows.append(
                {
                    "domain": "code",
                    "language": lang,
                    "group": i,
                    "variant": j,
                    "split": split,
                    "id": "code" + pair,
                    "prompt": text,
                }
            )
    rng.shuffle(rows)
    return rows


if __name__ == "__main__":
    for row in prompts():
        print(json.dumps(row, ensure_ascii=False))
