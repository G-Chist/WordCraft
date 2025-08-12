from flask import Flask, render_template, request, session, flash, url_for
import numpy as np
import random
# from secret_key import secretkey  <- uncomment this to set up your app
from annoy import AnnoyIndex

# TODO: better UI
# TODO: try different word vector databases

app = Flask(__name__)
app.secret_key = 'NEVER PUSH KEYS'

# Load GloVe word vectors into Dict[str, List(float)]
glove_dict = {}
with open("static/glove.6B.50d.short.txt", "r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split()
        if not parts:
            continue
        word = parts[0]
        vector = list(map(float, parts[1:]))
        glove_dict[word] = vector

# Load English nouns into List(str)
list_nouns = []
with open("static/top_english_nouns_lower_10000.txt", "r", encoding="utf-8") as f:
    for line in f:
        word = line.strip()
        if word in glove_dict:
            list_nouns.append(word)

# Build Annoy index
embedding_dim = len(next(iter(glove_dict.values())))
# angular = cosine similarity
annoy_index = AnnoyIndex(embedding_dim, 'angular')

id_to_word = {}
for idx, word in enumerate(list_nouns):
    vector = glove_dict[word]
    annoy_index.add_item(idx, vector)
    id_to_word[idx] = word

annoy_index.build(20)  # increase the number of trees for better accuracy


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def not_substrs(a, b, c):
    if a in b or b in a or a in c or b in c or c in a or c in b:
        return False
    return True


def closest_noun_to_vector(target_vec, blacklist, n_candidates=20):
    """
    target_vec: List[float] or np.array
    blacklist: List[str] of length >= 2
    n_candidates: how many closest words to check from Annoy
    """
    idxs = annoy_index.get_nns_by_vector(
        target_vec, n_candidates, include_distances=False)
    best_word = None
    best_sim = -1

    for idx in idxs:
        word = id_to_word[idx]
        if word in blacklist:
            continue
        if not_substrs(word, blacklist[0], blacklist[1]):
            # Compute exact cosine sim (Annoy returns approx angular distance)
            sim = cosine_similarity(target_vec, glove_dict[word])
            if sim > best_sim:
                best_sim = sim
                best_word = word

    return best_word, best_sim


@app.route('/wordcraft/<int:seed>', methods=['GET', 'POST'])
def wordcraft_function(seed):
    random.seed(seed)

    # Create persistent starter_words on first visit
    if f'seed_{seed}_starter' not in session:
        starter_words = random.sample(list_nouns, random.randint(5, 7))
        session[f'seed_{seed}_starter'] = starter_words
        session[f'seed_{seed}_crafted'] = []
        session[f'seed_{seed}_crafted_sums'] = []
        session[f'seed_{seed}_total'] = 0
    else:
        starter_words = session[f'seed_{seed}_starter']

    words_crafted = session.get(f'seed_{seed}_crafted', [])
    words_crafted_sums = session.get(f'seed_{seed}_crafted_sums', [])
    total = session.get(f'seed_{seed}_total')
    new_word = None

    if request.method == 'POST':
        word_one = request.form['word_one'].strip()
        word_two = request.form['word_two'].strip()
        vec1 = glove_dict.get(word_one)
        vec2 = glove_dict.get(word_two)

        allowed_words = starter_words + words_crafted

        if word_one not in allowed_words or word_two not in allowed_words:
            flash("Both words must be from the starter or crafted list.", "warning")
        elif word_one == word_two:
            flash("You must choose two different words.", "warning")
        elif (word_one in word_two or word_two in word_one) is True:
            flash("One word is a substring of the other.", "warning")
        elif vec1 is None or vec2 is None:
            flash("One or both words are not in the GloVe dictionary.", "warning")
        else:
            sum_vec = np.add(vec1, vec2)
            best_match_word, best_similarity = closest_noun_to_vector(
                sum_vec, blacklist=[word_one, word_two])

            if (best_match_word and best_match_word not in starter_words
                    and best_match_word not in words_crafted):
                new_word = best_match_word
                words_crafted.append(new_word)
                words_crafted_sums.append(f"{word_one} + {word_two}")
                session[f'seed_{seed}_crafted'] = words_crafted
                session[f'seed_{seed}_crafted_sums'] = words_crafted_sums
                session[f'seed_{seed}_total'] += 1
                total = session.get(f'seed_{seed}_total')
            else:
                flash("Sum did not produce a new valid word.", "warning")

    crafted_with_sums = list(zip(words_crafted, words_crafted_sums))
    return render_template(
        'wordcraftpage.html',
        starter_words=starter_words,
        words_crafted=words_crafted,
        words_crafted_sums=words_crafted_sums,
        crafted_with_sums=crafted_with_sums,
        new_word=new_word,
        total=total
    )


@app.route('/glove/<int:seed>', methods=['GET', 'POST'])
def glove_function(seed):
    if request.method == 'POST':
        todays_word = request.form['todays_word']
        word_one = request.form['word_one'].strip()
        word_two = request.form['word_two'].strip()

        vec1 = glove_dict.get(word_one)
        vec2 = glove_dict.get(word_two)
        target_vec = glove_dict.get(todays_word)

        if vec1 is not None and vec2 is not None and target_vec is not None and not_substrs(word_one, word_two, todays_word):
            sum_vec = np.add(vec1, vec2)
            similarity = cosine_similarity(target_vec, sum_vec)
            score = round(float(similarity), 4) * 1000
            best_match_word, best_similarity = closest_noun_to_vector(
                sum_vec, blacklist=[word_one, word_two])
            best_similarity *= 1000  # to standardize and match score
            # to standardize and match score
            best_similarity = round(float(best_similarity), 4)
        else:
            score = "Invalid input word(s)."
            best_match_word, best_similarity = "", ""
    else:
        random.seed(seed)  # use the seed to control randomness
        todays_word = random.choice(list_nouns)
        word_one = ""
        word_two = ""
        score = None
        best_match_word, best_similarity = "", ""

    return render_template(
        'glovepage.html',
        todays_word=todays_word,
        word_one=word_one,
        word_two=word_two,
        score=score,
        best_match_word=best_match_word,
        best_similarity=best_similarity
    )


@app.route('/')
def main_page():
    link = url_for('wordcraft_function', seed=random.randint(1, 100000))
    return f'Hi! Go to <a href="{link}">{link}</a>'


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001)  # Change port number as needed
