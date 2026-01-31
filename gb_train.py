import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.compose import ColumnTransformer

from sklearn.ensemble import RandomForestRegressor,GradientBoostingRegressor

from sklearn.metrics import r2_score,mean_squared_error,mean_absolute_error
from sklearn.model_selection import cross_val_score,GridSearchCV,RandomizedSearchCV


df = pd.read_csv('C:\\Users\\shjew\\OneDrive\\Desktop\\Final_Exam_ML\\insurance (1).csv')

df = df.drop_duplicates()

X = df.drop('charges',axis=1)
y = df['charges']

numeric_features = X.select_dtypes(include=['int64','float64']).columns.tolist()
categorical_features = X.select_dtypes(include=['object']).columns.tolist()

num_transformer = Pipeline(steps=[
    ('imputer',SimpleImputer(strategy='median')),   
    ('scaler',StandardScaler())
])

cat_transformer = Pipeline(steps=[
    ('imputer',SimpleImputer(strategy='most_frequent')),
    ('onehot',OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_transformer, numeric_features),
        ('cat', cat_transformer, categorical_features)
    ])

gb_model = GradientBoostingRegressor(
    n_estimators = 100,
    max_depth = 10,
    min_samples_split = 2,
    random_state=42
)

gb_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor), 
    ('model', gb_model)
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

gb_pipeline.fit(X_train, y_train)
y_pred = gb_pipeline.predict(X_test)

r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)

print(f'R2 Score: {r2}')
print(f'RMSE: {rmse}')  
print(f'MAE: {mae}')

with open('gb_model_pipeline.pkl', 'wb') as file:
    pickle.dump(gb_pipeline, file)