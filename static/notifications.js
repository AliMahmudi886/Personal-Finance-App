for (const button of document.querySelectorAll(".finance-flash-close")) {
    button.addEventListener("click", () => {
        const notification = button.closest(".finance-flash");
        const nextButton = notification.nextElementSibling?.querySelector(".finance-flash-close");
        notification.remove();
        if (nextButton) {
            nextButton.focus();
        } else {
            const main = document.querySelector("#main-content");
            main.focus({ preventScroll: true });
        }
    });
    button.hidden = false;
}
