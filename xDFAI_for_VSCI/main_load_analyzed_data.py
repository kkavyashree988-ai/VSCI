from content_dependency_analyzer import ContentDependecyAnalyzer


if __name__ == "__main__":
    file_path = "resNet_analyzed_data/content_dependency_summary_resNet.xlsx"

    content_dependency_analyzer = ContentDependecyAnalyzer(100)
    
    data = content_dependency_analyzer.load_content_dependence_results_from_excel(file_path)

    content_dependency_analyzer.plot_entropy_vs_similarity_new(data)