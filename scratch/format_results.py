import json
from pathlib import Path

def format_results():
    base_dir = Path(__file__).resolve().parent.parent
    eval_file = base_dir / "evaluation_results.json"
    
    if not eval_file.exists():
        print(f"Error: {eval_file} does not exist.")
        return
        
    with open(eval_file, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    results = data.get("results", [])
    
    for idx, case in enumerate(results):
        print(f"### Q{idx+1}: {case['question']}")
        print(f"- **Category**: `{case['category']}` | **Status**: `{case['correctness_status']}`")
        print(f"- **Source File(s)**: `{case['expected_source']}`")
        
        # Clean expected answer formatting
        expected = case['expected_answer'].strip().replace("\n", " ")
        print(f"- **Expected Answer**: {expected}")
        
        # Clean actual answer formatting
        actual = case['actual_answer'].strip()
        # Indent actual answer for nice formatting
        actual_indented = "\n  ".join(actual.split("\n"))
        print(f"- **Actual Model Answer**:\n  {actual_indented}")
        print("\n" + "-"*80 + "\n")

if __name__ == "__main__":
    format_results()
