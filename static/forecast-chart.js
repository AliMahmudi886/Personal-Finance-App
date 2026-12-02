const trend = document.querySelector(".forecast-trend");
if (trend) {
    const selection = trend.querySelector(".trend-selection");
    for (const point of trend.querySelectorAll(".trend-point")) {
        const showValue = () => { selection.textContent = point.getAttribute("aria-label"); };
        point.addEventListener("focus", showValue);
        point.addEventListener("pointerenter", showValue);
        point.addEventListener("click", showValue);
        point.addEventListener("keydown", (event) => {
            if (event.key === "Enter" || event.key === " ") {
                event.preventDefault();
                showValue();
            }
        });
    }
}
