const tabButtons = document.querySelectorAll(".tab-btn");
const closeButtons = document.querySelectorAll("[data-close]");

tabButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    const id = btn.dataset.modal;
    const modal = document.getElementById(id);
    if (modal) modal.classList.add("open");
  });
});

closeButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    const modal = btn.closest(".modal-backdrop");
    if (modal) modal.classList.remove("open");
  });
});

document.querySelectorAll(".modal-backdrop").forEach((modal) => {
  modal.addEventListener("click", (e) => {
    if (e.target === modal) modal.classList.remove("open");
  });
});
