import pandas as pd
import numpy as np

data = pd.read_csv('loan_data.csv')
# print(data['fico_score'].describe())
# print(data['default'].value_counts())

fico_scores = data['fico_score'].values
defaults = data['default'].values
# print(fico_scores[:5])   
# print(fico_scores[-5:])  
unique_scores = np.unique(fico_scores)
# print(len(unique_scores))

def log_likelihood(fico_scores, defaults, boundaries):
    log_like = 0
    for i in range(len(boundaries) - 1):
        mask = (fico_scores >= boundaries[i]) & (fico_scores < boundaries[i+1])
        n = np.sum(mask)
        k = np.sum(defaults[mask])
        if n > 0 and k > 0 and k < n:
            p = k / n
            log_like += k * np.log(p) + (n - k) * np.log(1 - p)
    return log_like

def find_best_boundaries(fico_scores, defaults, n_buckets):
    min_score = fico_scores.min()
    max_score = fico_scores.max() + 1
    unique_scores = np.unique(fico_scores)
    
    best_boundaries = [min_score]
    
    for bucket in range(n_buckets - 1):
        best_ll = -np.inf
        best_split = None
        
        for split in unique_scores:
            if split <= best_boundaries[-1]:
                continue
            boundaries = best_boundaries + [split, max_score]
            ll = log_likelihood(fico_scores, defaults, boundaries)
            if ll > best_ll:
                best_ll = ll
                best_split = split
        
        best_boundaries.append(best_split)
    
    best_boundaries.append(max_score)
    return sorted(best_boundaries)

boundaries = find_best_boundaries(fico_scores, defaults, 5)
print("Best boundaries:", boundaries)

def assign_rating(fico_score, boundaries):
    for i in range(len(boundaries) - 1):
        if boundaries[i] <= fico_score < boundaries[i+1]:
            return i + 1
    return len(boundaries) - 1

data['rating'] = data['fico_score'].apply(lambda x: assign_rating(x, boundaries))
print(data[['fico_score', 'default', 'rating']].head(10))
print(data.groupby('rating')['default'].mean())

