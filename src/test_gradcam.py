from gradcam import create_gradcam
import matplotlib.pyplot as plt

image_path = "data/raw/aptos2019/train_images/000c1434d8d7.png"

model_path = "models/best_model.pth"

predicted_class, probabilities, overlay = create_gradcam(
    image_path,
    model_path
)

class_names = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]

print("Predicted Class:", class_names[predicted_class])
print("Probabilities:", probabilities)

plt.figure(figsize=(7, 7))
plt.imshow(overlay)
plt.title("Grad-CAM Visualization")
plt.axis("off")

plt.savefig("results/gradcam_example.png")
plt.show()

print("Grad-CAM image saved successfully!")