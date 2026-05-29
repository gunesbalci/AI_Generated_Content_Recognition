from tkinter import *
from predict import *

def button_clicked(text,label,model,tokenizer):
    result = predict_text(model, tokenizer, text)
    label.config(text=result)

def create_top_frame(root):
    frame_top = Frame(root, bg="black")
    frame_top.place(relwidth=1, relheight=0.2)

    accuracy_titleL = Label(frame_top, text="ACCURACY", font=("Arial", 14), bg="#818181")
    precision_titleL = Label(frame_top, text="PRECISION", font=("Arial", 14), bg="#818181")
    recall_titleL = Label(frame_top, text="RECALL", font=("Arial", 14), bg="#818181")
    f1Score_titleL = Label(frame_top, text="F1 SCORE", font=("Arial", 14), bg="#818181")

    accuracy_valueL = Label(frame_top, text="0.99", font=("Arial", 30), bg="#818181")
    precision_valueL = Label(frame_top, text="0.98", font=("Arial", 30), bg="#818181")
    recall_valueL = Label(frame_top, text="0.97", font=("Arial", 30), bg="#818181")
    f1Score_valueL = Label(frame_top, text="0.98", font=("Arial", 30), bg="#818181")

    accuracy_titleL.place(relwidth=0.23, relheight=0.25, relx=0.01, rely=0.05)
    precision_titleL.place(relwidth=0.23, relheight=0.25, relx=0.26, rely=0.05)
    recall_titleL.place(relwidth=0.23, relheight=0.25, relx=0.51, rely=0.05)
    f1Score_titleL.place(relwidth=0.23, relheight=0.25, relx=0.76, rely=0.05)

    accuracy_valueL.place(relwidth=0.23, relheight=0.65, relx=0.01, rely=0.3)
    precision_valueL.place(relwidth=0.23, relheight=0.65, relx=0.26, rely=0.3)
    recall_valueL.place(relwidth=0.23, relheight=0.65, relx=0.51, rely=0.3)
    f1Score_valueL.place(relwidth=0.23, relheight=0.65, relx=0.76, rely=0.3)

def create_bottom_frame(root, model, tokenizer):
    frame_bottom = Frame(root, bg="black")
    frame_bottom.place(relwidth=1, relheight=0.8, rely=0.2)

    input_T = Text(frame_bottom, height=10, width=50)
    input_T.place(relwidth=0.46, relheight=0.7, relx=0.02, rely=0.1)

    sendInput_B = Button(frame_bottom, text="predict", 
        command=lambda: button_clicked(input_T.get("1.0", END), result_L, model, tokenizer), 
        font=("Arial", 30), bg="green", fg="white", activebackground="lightgreen", activeforeground="black")
    sendInput_B.place(relwidth=0.46, relheight=0.1, relx=0.02, rely=0.8)

    result_L = Label(frame_bottom, text="enter text", font=("Arial", 50), bg="black", fg="white")
    result_L.place(relwidth=0.46, relheight=0.8, relx=0.52, rely=0.1)

def create_gui():
    root = Tk()
    root.title("AI Detection System")
    root.geometry("1400x700") 

    model, tokenizer = load_model_and_tokenizer()

    create_top_frame(root)
    create_bottom_frame(root, model, tokenizer)

    root.mainloop()

create_gui()
