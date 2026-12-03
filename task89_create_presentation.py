
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

# Create presentation
prs = Presentation()
prs.slide_width = Inches(13.33)
prs.slide_height = Inches(7.5)

# Theme colors
BLUE = RGBColor(31, 78, 121)
WHITE = RGBColor(255, 255, 255)
DARK = RGBColor(40, 40, 40)

def add_slide(title, points):
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    # Background
    background = slide.background.fill
    background.solid()
    background.fore_color.rgb = WHITE

    # Title
    title_box = slide.shapes.add_textbox(
        Inches(0.6), Inches(0.4), Inches(12), Inches(0.8)
    )
    title_frame = title_box.text_frame
    title_frame.text = title
    title_para = title_frame.paragraphs[0]
    title_para.font.size = Pt(30)
    title_para.font.bold = True
    title_para.font.color.rgb = BLUE

    # Content
    content_box = slide.shapes.add_textbox(
        Inches(0.9), Inches(1.6), Inches(11.5), Inches(5.2)
    )
    frame = content_box.text_frame
    frame.word_wrap = True

    for index, point in enumerate(points):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = point
        paragraph.font.size = Pt(21)
        paragraph.font.color.rgb = DARK
        paragraph.space_after = Pt(18)
        paragraph.level = 0

    return slide

# Slide 1: Title
add_slide(
    "Mobile Price Analysis",
    [
        "Machine Learning Based Price Category Prediction",
        "Project Presentation",
        "Algorithm: Random Forest Classifier",
        "Dataset: train.csv",
        "Prepared by: Nitu Aaseri"
    ]
)

# Slide 2: Project Objective
add_slide(
    "Project Objective",
    [
        "Predict the price category of a mobile phone.",
        "Use technical specifications as input.",
        "Classify phones into four price categories (0 to 3).",
        "Understand the relationship between mobile features and price."
    ]
)

# Slide 3: Dataset
add_slide(
    "Dataset Information",
    [
        "Dataset file: train.csv",
        "Contains 2,000 records and 20 original columns.",
        "Target column: price_range",
        "Important features: RAM, battery_power, internal_memory, mobile_wt.",
        "Other features include camera, screen and connectivity specifications."
    ]
)

# Slide 4: Project Lifecycle
add_slide(
    "Project Lifecycle",
    [
        "1. Dataset collection",
        "2. Data understanding and preprocessing",
        "3. Exploratory Data Analysis",
        "4. Feature selection and preparation",
        "5. Model training",
        "6. Model evaluation",
        "7. Application development and deployment"
    ]
)

# Slide 5: Methodology
add_slide(
    "Machine Learning Methodology",
    [
        "Algorithm: Random Forest Classifier",
        "Input: Mobile phone technical specifications",
        "Target: price_range",
        "Dataset split: 80% training and 20% testing",
        "Random Forest combines multiple decision trees to make predictions."
    ]
)

# Slide 6: Model Performance
add_slide(
    "Model Performance",
    [
        "Previously recorded Random Forest accuracy: 87.25%.",
        "Accuracy measures the proportion of correct predictions.",
        "Other evaluation measures: Precision, Recall and F1-score.",
        "A confusion matrix helps identify classification errors.",
        "The result should be confirmed using the current test dataset."
    ]
)

# Slide 7: Key Findings
add_slide(
    "Key Findings and Business Value",
    [
        "RAM is an important feature in price category prediction.",
        "Battery and screen specifications also provide useful information.",
        "The model can quickly estimate a phone's price segment.",
        "It can support product comparison and product categorization."
    ]
)

# Slide 8: Challenges and Solutions
add_slide(
    "Challenges and Solutions",
    [
        "Data quality: checked and prepared the dataset.",
        "Feature handling: separated input features and target.",
        "Prediction errors: evaluated model performance.",
        "Application speed: used caching and efficient processing.",
        "Application failures: added logging and error handling."
    ]
)

# Slide 9: Deployment and Monitoring
add_slide(
    "Deployment and Monitoring",
    [
        "Develop the application using Streamlit.",
        "Deploy using a suitable hosting platform or Docker.",
        "Use logging to record application events and errors.",
        "Track prediction count and response time.",
        "Review application performance regularly."
    ]
)

# Slide 10: Limitations and Future Scope
add_slide(
    "Limitations and Future Improvements",
    [
        "The model predicts price categories, not exact prices.",
        "It does not use live market prices or discounts.",
        "Add updated mobile phone datasets.",
        "Compare additional machine learning algorithms.",
        "Improve accuracy and monitor model performance."
    ]
)

# Slide 11: Conclusion
add_slide(
    "Conclusion",
    [
        "The project uses machine learning for mobile price category prediction.",
        "Random Forest learns patterns from mobile phone specifications.",
        "The application can support product comparison and analysis.",
        "Thank You!"
    ]
)

# Save presentation
prs.save("task89_final_presentation.pptx")

print("Presentation created successfully!")
print("File: task89_final_presentation.pptx")
