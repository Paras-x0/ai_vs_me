import pygame
import sys
import random
import os
import torch
import torch.nn as nn
import torch.optim as optim

from Player import Ghost_Player
from hero import Hero_Player
from HeroBrain import HeroBrain

# -------------------- INIT --------------------
pygame.init()

WIDTH, HEIGHT = 800, 600
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Ghost vs Hero (RL)")

clock = pygame.time.Clock()

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

# -------------------- GAME OBJECTS --------------------
ghost = Ghost_Player(100, 420)   
hero = Hero_Player(600, 420)     

# -------------------- RL SETUP --------------------
MODEL_PATH = "hero_brain.pth"

GAMMA = 0.95
EPSILON = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.995

brain = HeroBrain()

if os.path.exists(MODEL_PATH):
    brain.load_state_dict(torch.load(MODEL_PATH))
    

optimizer = optim.Adam(brain.parameters(), lr=0.001)
loss_fn = nn.MSELoss()

font = pygame.font.SysFont(None, 24)

# -------------------- MAIN LOOP --------------------
running = True
while running:
    screen.fill(BLACK)

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
            pygame.quit()
            sys.exit()

    # -------- Ghost (Human) --------
    ghost.update()

    # -------- HERO AI --------
    state = hero.get_state(ghost)

    # Epsilon-greedy action selection
    if random.random() < EPSILON:
        action = random.randint(0, 3)
    else:
        with torch.no_grad():
            action = torch.argmax(brain(state)).item()

    hero.act(action)

    # -------- REWARD --------
    reward = -0.1  # living penalty

    distance = abs(hero.rect.x - ghost.rect.x)
    reward -= distance * 0.005

    if hero.state == "attack" and distance < 50:
        ghost.hp -= 5
        reward += 20

    if ghost.state == "attack" and distance < 50:
        hero.hp -= 5
        reward -= 20

    if ghost.hp <= 0:
        reward += 100

    if hero.hp <= 0:
        reward -= 100

    # -------- NEXT STATE --------
    next_state = hero.get_state(ghost)

    # -------- Q-LEARNING UPDATE --------
    q_values = brain(state)

    with torch.no_grad():
        next_q_values = brain(next_state)
        max_next_q = torch.max(next_q_values)

    target = q_values.clone()
    target[action] = reward + GAMMA * max_next_q

    loss = loss_fn(q_values, target)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # -------- EPISODE END --------
    if hero.hp <= 0 or ghost.hp <= 0:
        torch.save(brain.state_dict(), MODEL_PATH)
        print("Model saved | ε =", round(EPSILON, 3))

        # ----- SHOW WINNER -----
        if hero.hp <= 0:
            text = font.render("GHOST WINS!", True, WHITE)
        else:
            text = font.render("HERO WINS!", True, WHITE)

        screen.blit(text, (300, 100))
        pygame.display.flip()   

        pygame.time.delay(2000) 

        # ----- RESET -----
        hero.reset()
        ghost.reset()

        EPSILON = max(EPSILON * EPSILON_DECAY, EPSILON_MIN)

    # -------- DRAW --------
    ghost.draw(screen)
    hero.draw(screen)

    screen.blit(font.render(f"Ghost HP: {ghost.hp}", True, WHITE), (20, 20))
    screen.blit(font.render(f"Hero HP: {hero.hp}", True, WHITE), (620, 20))
    screen.blit(font.render(f"Epsilon: {EPSILON:.2f}", True, WHITE), (330, 20))

    pygame.display.flip()
    clock.tick(60)
