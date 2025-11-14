// // Scroll reveal animation
// window.addEventListener('scroll', () => {
//   document.querySelectorAll('.page-section').forEach(section => {
//     const rect = section.getBoundingClientRect();
//     if (rect.top < window.innerHeight - 100) {
//       section.classList.add('visible');
//     }
//   });
// });

// // Crop recommender form (integrate with your ML API)
// document.getElementById('cropForm').addEventListener('submit', async function(e) {
//     e.preventDefault();
//     const formData = new FormData(e.target);
//     const data = Object.fromEntries(formData.entries());

//     // API call
//     const res = await fetch('/predict', {
//         method: 'POST',
//         headers: { 'Content-Type': 'application/json' },
//         body: JSON.stringify(data)
//     });
//     const result = await res.json();

//     // Show result card and hide form card
//     document.querySelector('.form-card').style.display = 'none';
//     const resultDiv = document.getElementById('result');
//     resultDiv.style.display = 'block';

//     // Render result content
//     resultDiv.innerHTML = `
//       <div class="result-header">
//         <h2>🌱 Recommended Crop</h2>
//       </div>
//       <div class="result-body">
//         <p class="crop-name">${result.crop}</p>
//         <h3 class="fertilizer-title">Fertilizers to Use:</h3>
//         <ul class="fertilizer-list">
//           ${result.fertilizers.map(f => `<li>${f}</li>`).join('')}
//         </ul>
//       </div>
//       <button class="try-again-btn" onclick="location.reload()">Try Another</button>
//     `;
// });

document.getElementById('cropForm').addEventListener('submit', async function(e) {
    e.preventDefault();

    const formData = new FormData(e.target);
    const data = Object.fromEntries(formData.entries());

    // Convert string inputs to numbers
    ['N', 'P', 'K', 'temperature', 'humidity', 'pH', 'rainfall'].forEach(key => {
        if (data[key]) {
            data[key] = parseFloat(data[key]);
        }
    });

    try {
        const response = await fetch('http://127.0.0.1:5000/predict', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify(data)
        });

        const result = await response.json();

        // Hide form and show result
        document.getElementById('cropForm').style.display = 'none';
        const resultDiv = document.getElementById('result');
        resultDiv.style.display = 'block';

        resultDiv.innerHTML = `
            <div class="result-header">
                <h2>Recommended Crop</h2>
            </div>
            <div class="result-body">
                <p class="crop-name">${result.crop}</p>
                <h3 class="fertilizer-title">Fertilizers to Use</h3>
                <ul class="fertilizer-list">
                    ${result.fertilizers.map(f => `<li>${f}</li>`).join('')}
                </ul>
            </div>
            <div>
                <button onclick="location.reload()">Try Again</button>
            </div>`;

    } catch (error) {
        console.error('Error:', error);
        alert('Failed to get recommendation. Check console for details.');
    }
});
