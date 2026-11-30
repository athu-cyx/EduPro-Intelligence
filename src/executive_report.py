
from src.report_common import (
    OUTPUT, eda, cluster, hierarchy, rec, ev, prep,
    segments, categories, monthly, audit, tests,
    lift_text, precision_gap, hit_gap, pd,
    create_document, cover, heading, paragraph,
    table, figure, metrics_table, decimal,
    percent, number
)

def executive_summary():

    doc = create_document("Executive Summary")

    doc.add_heading("EduPro Intelligence", level=0)
    doc.add_heading(
        "Executive Summary for Government Stakeholders",
        level=1
    )

    paragraph(doc,
        "Purpose: Evaluate the feasibility of data-driven "
        "learner segmentation and personalized course discovery."
    )

    heading(doc, "Project Overview")

    paragraph(doc,
        f"The system analyzed {number(eda['total_learners'])} "
        f"learners, {eda['total_courses']} courses and "
        f"{number(eda['total_transactions'])} transactions "
        f"across {eda['total_categories']} course categories."
    )

    heading(doc, "Key Findings")

    table(doc, ["Indicator", "Result"], [
        ["Learner segments", cluster["selected_clusters"]],
        ["Learners receiving recommendations",
         number(rec["learners_with_recommendations"])],
        ["Learners receiving suggested paths",
         number(rec["learners_with_learning_paths"])],
        ["Sparse profiles", number(prep["sparse_learners"])],
        ["Silhouette score", decimal(ev["silhouette_score"])],
        ["Personalized Precision@5",
         percent(ev["personalized_precision_at_5"])],
        ["Baseline Precision@5",
         percent(ev["baseline_precision_at_5"])],
        ["Engagement lift proxy", lift_text]
    ])

    paragraph(doc,
        f"The personalized system's hit-rate difference "
        f"was {hit_gap:+.4f} percentage points relative "
        f"to the popularity baseline. The findings are "
        f"preliminary and do not establish improved "
        f"course completion or learner retention."
    )

    heading(doc, "Potential Public-Sector Value")

    paragraph(doc,
        "Educational and workforce development programs could "
        "use aggregated learner analytics to understand course "
        "demand, support voluntary learning pathways and identify "
        "opportunities for targeted educational guidance."
    )

    heading(doc, "Stakeholder Recommendations")

    for text in [
        "Conduct a controlled pilot before large-scale deployment.",
        "Collect verified learning outcomes and completion records.",
        "Protect learner privacy through restricted data access.",
        "Evaluate fairness across demographic groups.",
        "Monitor recommendation relevance and educational outcomes."
    ]:
        doc.add_paragraph(text, style="List Bullet")

    heading(doc, "Conclusion")

    paragraph(doc,
        "EduPro demonstrates a functional educational "
        "analytics prototype. Further evaluation is required "
        "before making operational or policy decisions."
    )

    paragraph(doc,
        "Prepared for stakeholder consideration. No government "
        "endorsement or institutional partnership is asserted."
    )

    doc.save(OUTPUT / "EduPro_Executive_Summary.docx")
