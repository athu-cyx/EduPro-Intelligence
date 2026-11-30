
from src.research_report import research_paper
from src.executive_report import executive_summary
from src.report_common import OUTPUT

if __name__ == "__main__":
    research_paper()
    executive_summary()
    print("SUCCESS: Both reports generated")
    print(f"Output: {OUTPUT}")
