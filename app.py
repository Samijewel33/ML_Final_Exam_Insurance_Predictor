import gradio as gr
import pandas as pd
import pickle
import numpy as np

with open('gb_model_pipeline.pkl', 'rb') as file:  
    model = pickle.load(file)

    def preict_insurance_charge(age,sex,bmi,children,smoker,region):
        input_data = pd.DataFrame([[
            age,sex,bmi,children,smoker,region
        ]],
        
        columns= [
            'age','sex','bmi','children','smoker','region'
        ]
        )

        prediction = model.predict(input_data)
        return f'Predicted Insurance Charge: ${prediction[0]:.2f}'
    
    inputs = [
        gr.Number(label='Age'),
        gr.Dropdown(choices=['male','female'], label='Sex'),
        gr.Slider(16, 53.1, step=0.1, label="BMI"),
        gr.Slider(0, 4, step=1, label="Children"),
        gr.Radio(['Yes','No'], label="Smoker"),
        gr.Dropdown(['southwest','southeast','northwest','northeast'], label="Region")
    ]

    app = gr.Interface(
        fn=preict_insurance_charge,
        inputs=inputs,
        outputs='text',
        title='Insurance Charge Predictor'
    )

    app.launch(share=True)