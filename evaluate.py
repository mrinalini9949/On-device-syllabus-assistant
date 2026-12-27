import csv
import time
import tracemalloc

from app import REFUSAL, answer_question, build_idf, load_pages, make_chunks

CHUNK_SIZES = [120, 300]


def auto_correct(row, answer):
    if row["difficulty"] == "not-in-document":
        return int(answer.strip() == REFUSAL)
    keywords = [
        keyword.strip().lower()
        for keyword in row["expected_keywords"].split(";")
        if keyword.strip()
    ]
    if not keywords:
        return ""
    found = sum(keyword in answer.lower() for keyword in keywords)
    return int(found / len(keywords) >= 0.6)


def main():
    with open("questions.csv", newline="", encoding="utf-8-sig") as file:
        questions = list(csv.DictReader(file))

    pages = load_pages()
    print(f"Loaded {len(pages)} pages and {len(questions)} questions.")
    print("This runs 25 questions twice. It may take 10-20 minutes.")
    print("Keep the laptop plugged in and do not close PowerShell.")

    summary_lines = []
    fieldnames = [
        "chunk_size", "id", "difficulty", "question", "expected_answer",
        "expected_page", "answer", "sources", "time_seconds",
        "auto_correct", "manual_correct", "fabrication",
    ]

    with open("results.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for chunk_size in CHUNK_SIZES:
            tracemalloc.start()
            chunks = make_chunks(pages, chunk_size=chunk_size)
            idf = build_idf(chunks)
            times = []
            auto_scores = []

            for row in questions:
                start = time.time()
                answer, passages = answer_question(row["question"], chunks, idf)
                elapsed = time.time() - start
                times.append(elapsed)
                score = auto_correct(row, answer)
                if score != "":
                    auto_scores.append(score)

                writer.writerow({
                    "chunk_size": chunk_size,
                    "id": row["id"],
                    "difficulty": row["difficulty"],
                    "question": row["question"],
                    "expected_answer": row["expected_answer"],
                    "expected_page": row["expected_page"],
                    "answer": answer,
                    "sources": ";".join(
                        str(page) for page in sorted({c["page"] for c in passages})
                    ),
                    "time_seconds": round(elapsed, 2),
                    "auto_correct": score,
                    "manual_correct": "",
                    "fabrication": "",
                })
                file.flush()
                print(
                    f"chunk={chunk_size} question={row['id']}/25 "
                    f"time={elapsed:.2f}s auto_correct={score}"
                )

            current_memory, peak_memory = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            average_time = sum(times) / len(times)
            auto_accuracy = (
                100 * sum(auto_scores) / len(auto_scores) if auto_scores else 0
            )
            line = (
                f"Chunk size {chunk_size}: chunks={len(chunks)}, "
                f"auto accuracy={auto_accuracy:.1f}%, "
                f"average time={average_time:.2f}s, "
                f"peak Python memory={peak_memory / (1024 * 1024):.2f} MB"
            )
            print(line)
            summary_lines.append(line)

    summary_lines.append(
        "Note: peak Python memory excludes the separate Ollama model process. "
        "The qwen2.5:3b model file is about 1.9 GB on disk."
    )
    summary_lines.append(
        "Manual check required: fill manual_correct and fabrication in "
        "results.csv. Auto accuracy can miss extra wrong details."
    )
    with open("summary.txt", "w", encoding="utf-8") as file:
        file.write("\n".join(summary_lines))

    print("Done. Created results.csv and summary.txt")


if __name__ == "__main__":
    main()