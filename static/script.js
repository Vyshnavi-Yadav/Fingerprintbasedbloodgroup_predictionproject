document
  .getElementById("upload-form")
  .addEventListener("submit", function (event) {
    event.preventDefault();

    let formData = new FormData();
    let fileInput = document.getElementById("file").files[0];

    if (!fileInput) {
      alert("Please upload a fingerprint image.");
      return;
    }

    formData.append("file", fileInput);

    fetch("/predict", {
      method: "POST",
      body: formData,
    })
      .then((response) => response.json())
      .then((data) => {
        if (data.error) {
          document.getElementById("result").innerText = "Error: " + data.error;
          document.getElementById("result").style.color = "red";
        } else {
          document.getElementById("result").innerText =
            "Predicted Blood Group: " + data.blood_group;
          document.getElementById("result").style.color = "green";
        }
      })
      .catch((error) => console.error("Error:", error));
  });
