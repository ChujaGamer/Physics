T = [1, 1, 1,
     0, 1, 0,
     0, 1, 0]

L = [1, 0, 0,
     1, 0, 0,
     1, 1, 1]

training_data = [(T, 1), (L, 0)]

weights = [0]*9
bias = 0
learning_rate = 1
mistakes_per_epoch = []

def predict(pattern):
    score = sum(w * x for w, x in zip(weights, pattern)) + bias
    output = 1 if score >= 0 else 0
    return score, output

for epoch in range(1, 101):
    mistakes = 0
    for pattern, target in training_data:
        score, output = predict(pattern)
        error = target - output
        if error != 0:
            mistakes += 1
            for i in range(9):
                weights[i] += learning_rate * error * pattern[i]
            bias += learning_rate * error
    mistakes_per_epoch.append(mistakes)
    if mistakes == 0:
        break

print("Final weights:", weights)
print("Final bias:", bias)
print("Mistakes per epoch:", mistakes_per_epoch)

print("\nReference-pattern tests")
for name, pattern, target in [("T", T, 1),("L", L, 0)]:
    score, output = predict(pattern)
    print(name, "Score:", score, "Output:", output)

print("\nSingle-pixel-change tests")
correct = 0
total = 0

for name, original, target in [("T", T, 1), ("L", L, 1)]:
    for position in range(9):
        changed = original.copy()
        changed[position] = 1 - changed[position]
        score, output = predict(changed)
        correct += int(output == target)
        total += 1
        print(
            name, 
            "Changed pixel:", position + 1,
            "Score:", score,
            "Output:", output,
            "Correct:", output == target
        )

accuracy = correct / total * 100
print("\nAltered-pattern accuracy:", accuracy, "%")