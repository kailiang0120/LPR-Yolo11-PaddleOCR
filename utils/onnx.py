import ultralytics

model = ultralytics.YOLO("../models/yolo11s_ft.pt")
model.export(format="onnx")
