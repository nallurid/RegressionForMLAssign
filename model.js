// -------------------------
// 1. Scaler Values (FROM PYTHON)
// -------------------------
const featureMean = [
    316.19625,
    106.505,
    3.06125,
    2.979500002115965,
    2.986500002145767,
    3.0371125051379204,
    0.50875
];

const featureStd = [
    15.015250112385733,
    8.434451671567041,
    1.426533714112643,
    1.1662888840914776,
    1.1627522386944809,
    0.5886699358565339,
    0.4999234316372869
];

// Standardize input values
function standardize(values) {
    return values.map((v, i) => (v - featureMean[i]) / featureStd[i]);
}

// -------------------------
// 2. Load ONNX Model
// -------------------------
let session;

async function loadModel() {
    session = await ort.InferenceSession.create("graduate_admissions.onnx");
    console.log("Model loaded successfully!");
}

loadModel();

// -------------------------
// 3. Predict from Form
// -------------------------
document.getElementById("predictForm").addEventListener("submit", async (e) => {
    e.preventDefault();

    const inputValues = [
        parseFloat(document.getElementById("gre").value),
        parseFloat(document.getElementById("toefl").value),
        parseFloat(document.getElementById("ur").value),
        parseFloat(document.getElementById("sop").value),
        parseFloat(document.getElementById("lor").value),
        parseFloat(document.getElementById("gpa").value),
        parseFloat(document.getElementById("res").value)
    ];

    const scaled = standardize(inputValues);

    const inputTensor = new ort.Tensor("float32", Float32Array.from(scaled), [1, 7]);

    const results = await session.run({ input: inputTensor });

    const prediction = results.output.data[0];

    document.getElementById("result").innerHTML =
        `<b>Predicted Chance of Admission:</b> ${(prediction * 100).toFixed(2)}%`;
});
