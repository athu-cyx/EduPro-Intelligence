
from src.report_common import (
    OUTPUT, eda, cluster, hierarchy, rec, ev, prep,
    segments, categories, monthly, audit, tests,
    lift_text, precision_gap, hit_gap, pd,
    create_document, cover, heading, paragraph,
    table, figure, metrics_table, decimal,
    percent, number
)

def research_paper():

    doc = create_document("Research Paper")
    cover(doc, "Data Science and Machine Learning Research Paper")

    heading(doc, "Abstract")

    paragraph(doc,
        f"This study develops a learner segmentation and "
        f"personalized course recommendation system for EduPro. "
        f"The dataset contains {number(eda['total_learners'])} "
        f"learners, {eda['total_courses']} courses and "
        f"{number(eda['total_transactions'])} transactions. "
        f"Nine behavioral features were engineered. K-Means "
        f"identified {cluster['selected_clusters']} clusters, "
        f"with a training silhouette score of "
        f"{decimal(ev['silhouette_score'])}. Hierarchical "
        f"clustering provided an independent algorithmic "
        f"comparison on the same training profiles. "
        f"A four-component hybrid recommendation engine "
        f"generated course rankings and learning paths. "
        f"Chronological evaluation produced a Precision@5 "
        f"of {percent(ev['personalized_precision_at_5'])} "
        f"and a relative hit-rate lift proxy of {lift_text}. "
        f"The results support a functional personalization "
        f"prototype while highlighting the limitations of "
        f"sparse enrollment histories and offline evaluation."
    )

    paragraph(doc,
        "Keywords: learner segmentation, K-Means, hierarchical "
        "clustering, personalized learning, recommendation "
        "systems, educational analytics."
    )

    heading(doc, "1. Introduction")

    paragraph(doc,
        "Online learners exhibit different interests, activity "
        "levels and course preferences. Uniform recommendations "
        "do not account for these differences. EduPro requires "
        "a structured behavioral segmentation framework to "
        "support relevant course discovery and personalized "
        "learning journeys."
    )

    heading(doc, "2. Problem Statement and Objectives")

    paragraph(doc,
        "The project addresses generic recommendations, limited "
        "behavioral understanding and the absence of a structured "
        "learner segmentation framework."
    )

    for text in [
        "Construct learner-level demographic and behavioral profiles.",
        "Identify learner segments using unsupervised learning.",
        "Develop cluster-aware personalized recommendations.",
        "Validate segmentation and recommendation performance.",
        "Present findings through an interactive Streamlit dashboard."
    ]:
        doc.add_paragraph(text, style="List Bullet")

    heading(doc, "3. Dataset and Data Preparation")

    table(doc, ["Dataset", "Fields Used"], [
        ["Users", "UserID, Age, Gender"],
        ["Courses", "CourseID, CourseCategory, CourseType, "
                    "CourseLevel, CourseRating, CourseName"],
        ["Transactions", "UserID, CourseID, TransactionDate, "
                         "Amount, TransactionID"]
    ])

    paragraph(doc,
        "The datasets were validated for missing values, duplicate "
        "records, invalid identifiers, dates, amounts and ratings. "
        "Transactions were joined to user and course records using "
        "many-to-one relationships. The original workbook was "
        "preserved."
    )

    heading(doc, "4. Exploratory Data Analysis")

    table(doc, ["Indicator", "Observed Value"], [
        ["Learners", number(eda["total_learners"])],
        ["Courses", number(eda["total_courses"])],
        ["Transactions", number(eda["total_transactions"])],
        ["Course categories", eda["total_categories"]],
        ["Average learner age", eda["average_learner_age"]],
        ["Average course rating", eda["average_course_rating"]],
        ["Average transactions per learner",
         eda["average_transactions_per_learner"]],
        ["Total transaction amount",
         f"{eda['total_transaction_amount']:,.2f}"],
        ["Average total spending per learner",
         f"{eda['average_spending_per_learner']:,.2f}"],
        ["First transaction", eda["first_transaction_date"]],
        ["Last transaction", eda["last_transaction_date"]]
    ])

    paragraph(doc,
        f"The most frequently enrolled course category was "
        f"{eda['most_popular_category']}. "
        f"The most frequent course level was "
        f"{eda['most_popular_course_level']}, while "
        f"{eda['most_popular_course_type']} was the most "
        f"frequent course type. These indicators represent "
        f"observed enrollment transactions, not completion."
    )

    heading(doc, "Category-Level Analysis")

    table(doc, ["Category", "Transactions", "Learners"], [
        [
            row["CourseCategory"],
            int(row["EnrollmentTransactions"]),
            int(row["UniqueLearners"])
        ]
        for _, row in categories.sort_values(
            "EnrollmentTransactions",
            ascending=False
        ).iterrows()
    ])

    peak = monthly.loc[
        monthly["EnrollmentTransactions"].idxmax()
    ]

    paragraph(doc,
        f"The highest monthly enrollment count was "
        f"{int(peak['EnrollmentTransactions']):,}, "
        f"recorded in "
        f"{pd.Timestamp(peak['TransactionDate']):%B %Y}."
    )

    heading(doc, "5. Feature Engineering")

    table(doc, ["Feature", "Operational Definition"], [
        ["Total courses", "Number of distinct enrolled courses"],
        ["Average courses per category",
         "Distinct courses / explored categories"],
        ["Enrollment frequency",
         "Transaction count / observation months"],
        ["Preferred category", "Most frequent distinct-course category"],
        ["Preferred level", "Most frequent distinct-course level"],
        ["Average course rating", "Mean rating of distinct enrolled courses"],
        ["Average spending", "Mean transaction amount per learner"],
        ["Diversity score", "Number of distinct course categories"],
        ["Learning depth index",
         "(Advanced courses + 1) / (Beginner courses + 1)"]
    ])

    paragraph(doc,
        "Preference ties were resolved alphabetically. "
        "The learning depth ratio includes smoothing to prevent "
        "division by zero. Demographic variables were retained "
        "for descriptive analysis rather than model fitting."
    )

    heading(doc, "6. Data Preprocessing")

    paragraph(doc,
        f"Seven numerical features were standardized using "
        f"StandardScaler and two categorical features were "
        f"one-hot encoded, resulting in "
        f"{prep['encoded_features']} model input features. "
        f"The model was fitted using "
        f"{number(prep['training_learners'])} learners with at "
        f"least two distinct enrolled courses. "
        f"{number(prep['sparse_learners'])} sparse profiles "
        f"were retained for subsequent segment assignment."
    )

    heading(doc, "7. Learner Segmentation")

    paragraph(doc,
        f"K-Means was evaluated across candidate cluster "
        f"counts. The elbow method suggested "
        f"{cluster['elbow_candidate']} clusters, while maximum "
        f"training silhouette selected "
        f"{cluster['selected_clusters']}. The silhouette "
        f"coefficient measures cohesion and separation [1]. "
        f"Principal Component Analysis was used for two-dimensional "
        f"visualization, not for primary model training. "
        f"Ward hierarchical clustering was evaluated using "
        f"the same reliable profiles [2]."
    )

    table(doc, ["Segment", "Learners", "Avg. Courses",
                "Avg. Diversity", "Dominant Level"], [
        [
            row["Segment"],
            int(row["LearnerCount"]),
            f"{row['AverageCourses']:.2f}",
            f"{row['AverageDiversity']:.2f}",
            row["DominantLevel"]
        ]
        for _, row in segments.iterrows()
    ])

    for _, row in segments.iterrows():

        paragraph(doc,
            f"{row['Segment']} includes "
            f"{int(row['LearnerCount']):,} learners, with "
            f"{row['AverageCourses']:.2f} distinct courses "
            f"on average. Its dominant preferred category "
            f"is {row['DominantCategory']} and its dominant "
            f"preferred level is {row['DominantLevel']}. "
            f"The segment contains "
            f"{int(row['SparseLearners']):,} sparse profiles."
        )

    paragraph(doc,
        f"The adjusted Rand index is "
        f"{decimal(hierarchy['adjusted_rand_index'])}. "
        f"This indicates the degree of agreement between "
        f"the clustering algorithms rather than predictive "
        f"classification accuracy. The all-assigned silhouette "
        f"score is "
        f"{decimal(cluster['all_assigned_silhouette_score'])}."
    )

    heading(doc, "8. Personalized Recommendation Methodology")

    table(doc, ["Component", "Weight"], [
        ["Content-based cosine similarity", "35%"],
        ["Course popularity within learner cluster", "30%"],
        ["Similar learner preferences", "20%"],
        ["Normalized course rating", "15%"]
    ])

    paragraph(doc,
        "Content similarity uses course category, type and level. "
        "The similar-learner component uses up to 30 positively "
        "similar learner profiles. The weighted component scores "
        "form a ranking score rather than an enrollment probability. "
        "Previously enrolled courses are excluded."
    )

    paragraph(doc,
        f"The engine generated "
        f"{number(rec['total_ranked_candidates'])} ranked "
        f"eligible course candidates across "
        f"{number(rec['learners_with_recommendations'])} learners. "
        f"It produced personalized learning paths for "
        f"{number(rec['learners_with_learning_paths'])} learners. "
        f"Paths follow available beginner, intermediate and "
        f"advanced course levels within a selected category."
    )

    heading(doc, "9. Experimental Evaluation")

    paragraph(doc,
        f"The global chronological holdout used "
        f"{number(ev['training_transactions'])} historical "
        f"transactions and "
        f"{number(ev['testing_transactions'])} later transactions. "
        f"The training cutoff was {ev['training_cutoff_date']}. "
        f"Preprocessing and clustering were fitted again using "
        f"historical transactions. The evaluation covered "
        f"{number(ev['evaluated_learners'])} eligible learners."
    )

    metrics_table(doc)

    paragraph(doc,
        "Precision@5 measures the fraction of the five recommended "
        "courses matching observed future new enrollments. "
        "Hit Rate@5 measures the proportion of evaluated learners "
        "with at least one relevant recommendation. Engagement "
        "lift is calculated from the relative difference between "
        "personalized and baseline hit rates."
    )

    heading(doc, "10. Results and Discussion")

    paragraph(doc,
        f"The personalized engine differed from the popularity "
        f"baseline by {precision_gap:+.4f} percentage points "
        f"in Precision@5 and {hit_gap:+.4f} percentage points "
        f"in Hit Rate@5. These results do not establish "
        f"statistical significance or a causal improvement "
        f"in engagement. Strong agreement between clustering "
        f"algorithms should not be interpreted as proof of "
        f"high recommendation accuracy."
    )

    heading(doc, "11. Streamlit Application")

    paragraph(doc,
        "The application provides an overview dashboard, learner "
        "profile explorer, interactive cluster visualization, "
        "personalized recommendations and segment comparison "
        "panels. Users can select learners, inspect their assigned "
        "segments, filter courses by category or level and view "
        "suggested learning paths."
    )

    paragraph(doc,
        f"The automated project audit passed "
        f"{audit['passed']} of {audit['total_checks']} checks. "
        f"The dashboard passed {len(tests)} automated tests. "
        f"Visual appearance requires separate browser inspection."
    )

    heading(doc, "12. Practical Recommendations")

    for text in [
        "Use behavioral segments to support relevant course discovery.",
        "Treat sparse learner assignments as provisional.",
        "Offer recommendations as optional guidance, not restrictions.",
        "Collect completion and engagement data to improve validation.",
        "Conduct controlled experiments before claiming retention gains."
    ]:
        doc.add_paragraph(text, style="List Bullet")

    heading(doc, "13. Limitations")

    for text in ev["evaluation_limitations"]:
        doc.add_paragraph(text, style="List Bullet")

    for text in [
        "Historical availability and prerequisites are not verified.",
        "Transaction amounts have no confirmed currency designation.",
        "Recommendation weights were chosen heuristically.",
        "Offline results do not establish real-world causal impact.",
        "Learner-level information requires appropriate privacy controls."
    ]:
        doc.add_paragraph(text, style="List Bullet")

    heading(doc, "14. Conclusion")

    paragraph(doc,
        "EduPro integrates learner aggregation, behavioral "
        "segmentation and personalized course ranking into a "
        "functional analytical dashboard. The study demonstrates "
        "the feasibility of data-driven learning recommendations "
        "while identifying the need for stronger engagement data "
        "and real-world validation before operational adoption."
    )

    heading(doc, "References")

    for reference in [
        "[1] Rousseeuw, P. J. (1987). Silhouettes: A graphical "
        "aid to the interpretation and validation of cluster "
        "analysis. Journal of Computational and Applied "
        "Mathematics, 20, 53-65. "
        "https://doi.org/10.1016/0377-0427(87)90125-7",

        "[2] Ward, J. H. (1963). Hierarchical grouping to "
        "optimize an objective function. Journal of the "
        "American Statistical Association, 58, 236-244. "
        "https://doi.org/10.1080/01621459.1963.10500845",

        "[3] Scikit-learn documentation. Clustering. "
        "https://scikit-learn.org/stable/modules/clustering.html",

        "[4] EduPro Online Platform.xlsx. Supplied project "
        "dataset and derived analytical reports."
    ]:
        paragraph(doc, reference)

    figures = [
        ("eda/01_age_distribution.png", "Learner age distribution"),
        ("eda/02_gender_distribution.png", "Gender distribution"),
        ("eda/03_category_popularity.png", "Category popularity"),
        ("eda/04_course_levels.png", "Course level preferences"),
        ("eda/05_monthly_enrollment.png", "Monthly enrollments"),
        ("eda/06_spending_distribution.png", "Learner spending"),
        ("eda/07_course_ratings.png", "Course ratings"),
        ("eda/08_course_types.png", "Course type preferences"),
        ("clustering/01_elbow_method.png", "Elbow method"),
        ("clustering/02_silhouette_comparison.png", "Silhouette analysis"),
        ("clustering/03_learner_clusters.png", "PCA learner clusters"),
        ("clustering/04_segment_distribution.png", "Segment distribution"),
        ("hierarchical/01_hierarchical_dendrogram.png", "Dendrogram"),
        ("hierarchical/02_algorithm_comparison.png", "Algorithm comparison"),
        ("hierarchical/03_cluster_agreement.png", "Cluster agreement"),
        ("evaluation/recommendation_performance.png", "Recommendation evaluation")
    ]

    for i, (path, caption) in enumerate(figures, 1):

        if i % 2 == 1:
            doc.add_page_break()
            doc.add_heading("Appendix: Analytical Figures", level=2)

        figure(doc, path, f"Figure {i}. {caption}")

    doc.save(OUTPUT / "EduPro_Research_Paper.docx")
