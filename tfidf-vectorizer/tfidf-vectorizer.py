import math
from collections import Counter
import numpy as np
import threading

def tfidf_vectorizer(documents: list[str]) -> dict:
    """
    Returns a dictionary with tfidf_matrix and vocabulary.
    """
    # N - total number of documents (# of rows)
    doc_N = len(documents)
    
    # counter for document frequencies (df dictionary)
    corpus_counter = Counter()
    # list of Counter objects, one for each document
    document_counters = list()

    """
    construct:
        -term frequency per document (term-frequency)
        -document frequency per term (document-frequency) 
    """
    # for each document
    for doc in documents:
        # tokenize (lowercase and no whitespace)
        terms = doc.lower().split()
        # create a term counter for the document
        doc_counter = Counter(terms)
        # add to the list for each doc
        document_counters.append(doc_counter)
        # create/update the df dictionary
        corpus_counter.update(set(terms))
        # delete doc_counter and terms to free memory
        del terms, doc_counter

    # sort the df dictionary
    corpus_counter = dict(sorted(corpus_counter.items()))
    
    # construct a vocabulary (number of columns)
    vocabulary = list(corpus_counter.keys())
    
    # construct a column lookup and idf lookup
    column_lookup = dict()
    idf_lookup = dict()
    for index, token in enumerate(vocabulary):
        column_lookup[token] = index
        idf_lookup[token] = math.log(
            doc_N / float(corpus_counter[token])
        )
        
    # construct result matrix
    result = np.zeros(shape=(doc_N, len(vocabulary)), dtype=np.float64)

    for row, count in enumerate(document_counters):
        for token in count:
            result[row][column_lookup[token]] = (count[token] / float(count.total())) * idf_lookup[token] 
        
        
        


    return dict({"tfidf_matrix" : result, "vocabulary": vocabulary})
        
        
        
        
        
        
        
    



    

"""
Returns the term-frequency as a np.float64 number when given a document's term count (Counter) and a term (string). If length of the document list is zero, this function returns 0. Otherwise, it returns the term frequency for the given term in the document using the collections.Counter data type. 
"""
def term_frequency(term: str, document : Counter) -> np.float64:
    size_d = document.total()
    if document[term] >= 0 and size_d > 0:
        return np.float64(document[term]) / size_d
    else :
        return 0.0

"""
This function loops through a list of collections.Counter dicts for each document and returns the document frequency for the given term string. 
"""
def df(term: str, document_counts: list[dict])-> int:
    docs_with_term = 0
    for doc in document_counts:
        if doc[term] > 0:
            docs_with_term += 1
    return docs_with_term