import json, csv
from pathlib import Path
from rag import load_index, answer_question

def main():
    loaded=load_index()
    if not loaded:
        print("No index found. Run the Streamlit app and ingest PDFs first.")
        return
    chunks,vectors=loaded
    questions=json.loads(Path("evaluation_questions.json").read_text(encoding="utf-8"))
    rows=[]
    for item in questions:
        result=answer_question(item["question"],chunks,vectors)
        declined=result["answer"].strip().lower().startswith("not found in document")
        expected_decline=not item["answerable"]
        rows.append({
          "question":item["question"],"answerable":item["answerable"],
          "declined":declined,"correct_decision":declined==expected_decline,
          "answer":result["answer"],"sources":"; ".join(f'{s["source"]}:p{s["page"]}' for s in result["sources"])
        })
        print(f'\nQ: {item["question"]}\nA: {result["answer"]}')
    with open("evaluation_report.csv","w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    accuracy=sum(r["correct_decision"] for r in rows)/len(rows)
    false_answers=sum((not r["answerable"]) and (not r["declined"]) for r in rows)
    print(f"\nDecision accuracy: {accuracy:.1%}")
    print(f"Unanswerable questions incorrectly answered (potential hallucinations): {false_answers}/{sum(not q['answerable'] for q in questions)}")
    print("Saved evaluation_report.csv. Review each answer and citation manually.")

if __name__=="__main__": main()
