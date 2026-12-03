import os
import streamlit as st
import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image
from google import genai
from google.genai import types


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Industrial Defect Detection",
    page_icon="🔍"
)

st.title("AI-Based Industrial Defect Detection")

st.write(
    "Upload a steel surface image to identify its defect category "
    "and get practical corrective solutions in simple English."
)


# --------------------------------------------------
# 2. LOAD TRAINED RESNET18 MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():

    checkpoint = torch.load(
        "defect_model.pth",
        map_location="cpu",
        weights_only=True
    )

    classes = checkpoint["classes"]

    model = models.resnet18(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features,
        len(classes)
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model, classes


model, classes = load_model()


# --------------------------------------------------
# 3. IMAGE PREPROCESSING
# --------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# 4. FALLBACK CORRECTIVE SOLUTIONS
# Used when Gemini is unavailable
# --------------------------------------------------

def get_fallback_solutions(defect_name):

    solutions = {

        "crazing": """
### 1. What is the defect?
Crazing appears as fine, interconnected cracks on the steel surface.

### 2. Why might it happen?
Possible causes include material stress or processing conditions.

### 3. How can we fix it?
1. Hold the affected steel for inspection.
2. Check the cracks' depth and extent.
3. Use an approved repair process only if the steel specifications permit it.
4. Replace the material if the cracks make it unsuitable for use.

### 4. How can we prevent it?
Review material quality and monitor forming and processing conditions.

### 5. When should an expert inspect it?
Have an expert inspect visible cracks before the material is accepted or repaired.
""",

        "inclusion": """
### 1. What is the defect?
An inclusion is unwanted material present within or on the steel.

### 2. Why might it happen?
Possible causes include impurities or problems during steel production.

### 3. How can we fix it?
1. Mark and isolate the affected area.
2. Inspect the defect to determine its depth.
3. Remove surface material only if the defect is shallow and an approved procedure permits it.
4. Reject or replace the steel if the defect affects its required quality.

### 4. How can we prevent it?
Improve raw-material checks and monitor steelmaking and casting processes.

### 5. When should an expert inspect it?
Seek inspection if the inclusion is deep or its effect on material quality is uncertain.
""",

        "patches": """
### 1. What is the defect?
Patches are areas with a different appearance or texture on the steel surface.

### 2. Why might it happen?
Possible causes include uneven processing, surface deposits, or differences in surface treatment.

### 3. How can we fix it?
1. Clean the surface to remove loose dirt.
2. Inspect the patch to identify its actual cause.
3. Use an approved cleaning, descaling, or finishing method appropriate to the confirmed problem.
4. Reinspect the steel before accepting it.

### 4. How can we prevent it?
Maintain consistent cleaning and monitor surface-processing conditions.

### 5. When should an expert inspect it?
Ask for inspection if the patch remains after cleaning or may indicate deeper surface damage.
""",

        "pitted_surface": """
### 1. What is the defect?
A pitted surface contains small holes or depressions in the steel.

### 2. Why might it happen?
Possible causes include corrosion or surface damage during processing.

### 3. How can we fix it?
1. Inspect the pits to determine their depth and extent.
2. If corrosion is confirmed, remove it using an approved method.
3. Apply a suitable protective coating if appropriate for the steel and its intended use.
4. Replace the material if the pits compromise required thickness or quality.

### 4. How can we prevent it?
Control moisture, protect stored steel, and inspect surfaces regularly.

### 5. When should an expert inspect it?
Seek inspection when pits are deep, widespread, or may affect the material's strength.
""",

        "rolled-in_scale": """
### 1. What is the defect?
Rolled-in scale occurs when oxide scale becomes pressed into the steel surface during rolling.

### 2. Why might it happen?
Possible causes include insufficient scale removal or unsuitable rolling conditions.

### 3. How can we fix it?
1. Inspect the affected area and determine the defect depth.
2. Use an approved descaling method if suitable.
3. Consider grinding only if permitted by the product specifications.
4. Reinspect the surface and reject material that does not meet quality requirements.

### 4. How can we prevent it?
Improve scale removal and monitor reheating and rolling processes.

### 5. When should an expert inspect it?
Ask for inspection if the defect is deep or the required surface quality cannot be achieved.
""",

        "scratches": """
### 1. What is the defect?
Scratches appear as lines or grooves on the steel surface.

### 2. Why might it happen?
Possible causes include contact with sharp objects, rollers, or handling equipment.

### 3. How can we fix it?
1. Clean the surface and inspect the scratch depth.
2. For superficial scratches, use an approved finishing method if permitted.
3. Do not grind deep scratches without checking the permitted material thickness.
4. Hold the steel for inspection if the scratch is deep or affects its intended use.

### 4. How can we prevent it?
Inspect rollers and handling equipment, remove sharp contact points, and handle steel carefully.

### 5. When should an expert inspect it?
Seek inspection if the scratch is deep, widespread, or may affect product quality.
"""
    }

    return solutions.get(
        defect_name,
        """
### Corrective action
1. Hold the affected steel for inspection.
2. Identify the defect's cause and severity.
3. Follow an approved repair procedure.
4. Reinspect the steel before accepting it.
"""
    )


# --------------------------------------------------
# 5. GENERATE CORRECTIVE SOLUTIONS USING GEMINI
# --------------------------------------------------

def generate_solutions(defect_name):

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        st.warning(
            "Gemini API key was not found. "
            "Showing built-in corrective solutions instead."
        )

        st.subheader("Corrective Solutions")
        st.markdown(
            get_fallback_solutions(defect_name)
        )
        return

    prompt = f"""
You are an assistant helping users understand steel surface defects.

The image classification model predicted:
{defect_name.replace("_", " ")}

Explain the result in simple English.

Use these headings:

1. What is the defect?
2. Why might it happen?
3. How can we fix it?
4. How can we prevent it?
5. When should an expert inspect it?

Give numbered, practical corrective steps.
Make the actions specific to the predicted defect.
Explain what should be done first and next.
For example, if corrosion is confirmed, suitable rust removal
and protective coating may be appropriate. Do not recommend
painting or oil for every type of defect.

Do not assume the exact cause or severity from the label alone.
Repairs must follow steel specifications and approved procedures.
Do not guarantee repair success.
"""

    response = None
    errors = []

    # Try the configured Gemini model names in order.
    # Model availability depends on the API key and service.
    model_names = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite"
]

    try:

        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=15000
            )
        )

        with st.spinner(
            "Gemini AI is preparing practical solutions..."
        ):

            for model_name in model_names:

                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            max_output_tokens=700,
                            temperature=0.3
                        )
                    )

                    if response and response.text:
                        break

                    response = None

                except Exception as error:
                    errors.append(
                        f"{model_name}: {str(error)}"
                    )
                    response = None

        if response and response.text:

            st.subheader(
                "AI-Generated Corrective Solutions"
            )

            st.markdown(response.text)

        else:

            st.warning(
                "Gemini is unavailable or could not return a response. "
                "Showing built-in corrective solutions instead."
            )

            st.subheader("Corrective Solutions")

            st.markdown(
                get_fallback_solutions(defect_name)
            )

            if errors:
                with st.expander("Gemini error details"):
                    for error in errors:
                        st.text(error)

    except Exception as error:

        st.warning(
            "Gemini could not be reached. "
            "Showing built-in corrective solutions instead."
        )

        st.subheader("Corrective Solutions")

        st.markdown(
            get_fallback_solutions(defect_name)
        )

        with st.expander("Gemini error details"):
            st.text(str(error))


# --------------------------------------------------
# 6. UPLOAD STEEL SURFACE IMAGE
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Choose a steel surface image",
    type=["jpg", "jpeg", "png"]
)


# --------------------------------------------------
# 7. PREDICT DEFECT AND DISPLAY SOLUTIONS
# --------------------------------------------------

if uploaded_file is not None:

    try:

        image = Image.open(
            uploaded_file
        ).convert("RGB")

        st.image(
            image,
            caption="Uploaded Steel Surface Image",
            width=400
        )

        if st.button("Detect Defect"):

            input_tensor = transform(
                image
            ).unsqueeze(0)

            with torch.no_grad():

                outputs = model(input_tensor)

                probabilities = torch.softmax(
                    outputs,
                    dim=1
                )

                confidence, predicted = torch.max(
                    probabilities,
                    dim=1
                )

            defect = classes[
                predicted.item()
            ]

            score = confidence.item() * 100

            st.subheader("Prediction Result")

            st.write(
                "Predicted Defect:",
                defect.replace("_", " ").title()
            )

            st.write(
                f"Model Confidence: {score:.2f}%"
            )

            st.caption(
                "Confidence is the model's score, not a guarantee "
                "that the prediction is correct."
            )

            st.divider()

            generate_solutions(defect)

    except Exception as error:

        st.error(
            f"Unable to process the uploaded image: {error}"
        )
