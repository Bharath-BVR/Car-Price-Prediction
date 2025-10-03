# Install required packages if not already installed
#pip install pandas numpy seaborn matplotlib scikit-learn imbalanced-learn flask

#import libraries
import pandas as pd

#read csv file
df=pd.read_csv('car data.csv')
df.shape

#To check the unique values
print(df['Seller_Type'].unique())
print(df['Fuel_Type'].unique())
print(df['Transmission'].unique())
print(df['Owner'].unique())

##check missing values
df.isnull().sum()

#describe the data
df.describe()

#keeping the required column by removing the car name column
final_dataset=df[['Year','Selling_Price','Present_Price','Kms_Driven','Fuel_Type','Seller_Type','Transmission','Owner']]

#import the library
from datetime import datetime

# Get the current year
current_year = datetime.now().year

#creating the 'Current Year' column and assigning the current year
final_dataset['Current Year']=current_year

#calculating the number of year
final_dataset['no_year']=final_dataset['Current Year']- final_dataset['Year']

#deleting the "Year" and "Current Year" column
final_dataset.drop(['Year'],axis=1,inplace=True)
final_dataset=final_dataset.drop(['Current Year'],axis=1)

#converting the catagorical data into numerical data
final_dataset=pd.get_dummies(final_dataset,drop_first=True)

#checking the correlation data 
final_dataset.corr()
import seaborn as sns
import matplotlib.pyplot as plt
 
#get correlations of each features in dataset
corrmat = final_dataset.corr()
top_corr_features = corrmat.index
plt.figure(figsize=(20,20))
#plot heat map
g=sns.heatmap(final_dataset[top_corr_features].corr(),annot=True,cmap="RdYlGn")
plt.show()

#storing the dependent ans independent feature
X=final_dataset.drop('Selling_Price',axis=1)
y=final_dataset['Selling_Price']

### Feature Importance(option for this dataset due to less no of features)
from sklearn.ensemble import ExtraTreesRegressor
model = ExtraTreesRegressor()
model.fit(X,y)

#print to see the feature importance
print(model.feature_importances_)

#plot graph of feature importances for better visualization
feat_importances = pd.Series(model.feature_importances_, index=X.columns)
feat_importances.nlargest(5).plot(kind='barh')
plt.show()

#Split the train and test data
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#import the RandomForestRegressor library 
from sklearn.ensemble import RandomForestRegressor

#training the model
regressor=RandomForestRegressor()

#hyperparameters tuning with RandomizedSearchCV
from sklearn.model_selection import RandomizedSearchCV
import numpy as np
# Number of trees in random forest
n_estimators = [int(x) for x in np.linspace(start = 100, stop = 1200, num = 12)]
# Number of features to consider at every split
max_features = ['auto', 'sqrt']
# Maximum number of levels in tree
max_depth = [int(x) for x in np.linspace(5, 30, num = 6)]
# max_depth.append(None)
# Minimum number of samples required to split a node
min_samples_split = [2, 5, 10, 15, 100]
# Minimum number of samples required at each leaf node
min_samples_leaf = [1, 2, 5, 10]

# Create the random grid
random_grid = {'n_estimators': n_estimators,
               'max_features': max_features,
               'max_depth': max_depth,
               'min_samples_split': min_samples_split,
               'min_samples_leaf': min_samples_leaf}

print(random_grid)

# Use the random grid to search for best hyperparameters
# First create the base model to tune
rf = RandomForestRegressor()

# Random search of parameters, using 3 fold cross validation, 
# search across 100 different combinations
rf_random = RandomizedSearchCV(estimator = rf, param_distributions = random_grid,scoring='neg_mean_squared_error', n_iter = 10, cv = 5, verbose=2, random_state=42, n_jobs = 1)

#Fit the model
rf_random.fit(X_train,y_train)

#To see the best parameters given by Randamized Search CV
rf_random.best_params_

#To know the best score
rf_random.best_score_

#checking the prediction
predictions=rf_random.predict(X_test)

from sklearn import metrics

# Train and Test predictions
y_train_pred = rf_random.predict(X_train)
y_test_pred = rf_random.predict(X_test)

# R² scores
training_score = metrics.r2_score(y_train, y_train_pred)
testing_score = metrics.r2_score(y_test, y_test_pred)
print(f"testing score = ",testing_score*100, "and training score = ",training_score*100)

#To find the score between y_test and predictions
print('R2:', metrics.r2_score(y_test, predictions))

#To print the errors 
print('MAE:', metrics.mean_absolute_error(y_test, predictions))
print('MSE:', metrics.mean_squared_error(y_test, predictions))
print('RMSE:', np.sqrt(metrics.mean_squared_error(y_test, predictions)))

#Import export the model using Pickle
import pickle
# open a file, where you want to store the data
file = open('Car_Price_Predicted_trained_model.pkl', 'wb')

# dump information to that file
pickle.dump(rf_random, file)