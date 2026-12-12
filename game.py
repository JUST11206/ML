import random

print("Guess the number")
count = 0
while True:
    user = int(input("Guess the number between 1 to 6 :")) 
    res  = random.randint(1,6)
    count += 1
    if user == res:
        print("You Win")
        print(f"You are win in {count} attempt")
        break
    else:
        print("Try Again")

    