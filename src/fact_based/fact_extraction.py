import spacy

nlp = spacy.load("en_core_web_lg")

def extract_entities(text):
    doc = nlp(text)
    return list(set([ent.text.strip() for ent in doc.ents]))

def extract_svo_triples(text):
    doc = nlp(text)
    svos = []
    for sent in doc.sents:
        subj, verb, obj = "", "", ""
        for token in sent:
            if "subj" in token.dep_:
                subj = token.text
                verb = token.head.text
                for child in token.head.children:
                    if "obj" in child.dep_:
                        obj = child.text
                if subj and verb and obj:
                    svos.append((subj, verb, obj))
    return svos
