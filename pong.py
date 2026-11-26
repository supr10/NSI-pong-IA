from davistk import *
from time import sleep
from random import random

import numpy as np
from stable_baselines3 import PPO

# On charge le modele d'IA
IA = PPO.load("pong_ai_super_style.zip", device="cpu") if __name__=="__main__" else None
# dimensions du jeu
hauteur_pong = 100
largeur_pong = 10
largeur_fenetre = 640
hauteur_fenetre = 480
distance_pong_bord = 30
rayon_balle = 10

framerate = 20    
direction_balle = (5, 0.5)  
position_balle = (320, 240)  
position_pong1 = 240
position_pong2 = 240

mouvement_ordi = lambda x:x

def reset():
    global direction_balle, position_pong1, position_balle, position_pong2
    direction_balle = (5, 0.5)  
    position_balle = (320, 240)  
    position_pong1 = 240
    position_pong2 = 240

def affiche_balle(position_balle):
    x, y = position_balle
    cercle(x, y, rayon_balle, "black", "black")


def affiche_pong(position_pong, droite_gauche):
    if droite_gauche == "gauche":
        x = distance_pong_bord
    else:
        x = largeur_fenetre - distance_pong_bord
    y = position_pong
    rectangle(x - largeur_pong / 2, y - hauteur_pong / 2, x + largeur_pong / 2, y + hauteur_pong / 2, "black", "black")


def mouvement_ordi_IA(position_balle, position_pong1):
    norm_bx = (position_balle[0] / 320.0) - 1.0
    norm_by = (position_balle[1] / 240.0) - 1.0
    norm_pdy = (position_pong1 / 240.0) - 1.0
    
    # FIXED: Match the 5-element observation array used during training
    obs = np.array([norm_bx, norm_by, norm_pdy, direction_balle[0] / 10.0, direction_balle[1] / 5.0], dtype=np.float32)
    
    action, _states = IA.predict(obs, deterministic=True)
    new_pos = position_pong1
    if action == 1:
        new_pos += 5
    elif action == 2:
        new_pos -= 5
        
    return max(0, min(hauteur_fenetre, new_pos))

def mouvement_ordi_ALGO(position_balle, position_pong1):
    if position_balle[1]>position_pong1:
        return position_pong1+5
    elif position_balle[1]<position_pong1:
        return position_pong1-5
    return position_pong1

def detection_impact_pong(position_pong1, position_pong2, position_balle, direction_balle):
    x, y = position_balle
    dx, dy = direction_balle
    x_pong1, y_pong1 = distance_pong_bord, position_pong1
    x_pong2, y_pong2 = largeur_fenetre - distance_pong_bord, position_pong2
    balle_sur_pong1 = y < y_pong1 + hauteur_pong / 2 and y > y_pong1 - hauteur_pong / 2 and x - rayon_balle < x_pong1 + largeur_pong / 2 and x - rayon_balle > x_pong1 - largeur_pong / 2
    balle_sur_pong2 = y < y_pong2 + hauteur_pong / 2 and y > y_pong2 - hauteur_pong / 2 and x + rayon_balle < x_pong2 + largeur_pong / 2 and x + rayon_balle > x_pong2 - largeur_pong / 2
    if balle_sur_pong1:
        return -dx, dy + (y - y_pong1)/100
    if balle_sur_pong2:
        return -dx, dy + (y - y_pong2)/100
    return dx, dy

def toucheraquetteia(p1, bd, bd2):
    x, y = bd
    dx, dy = bd2
    png = p1
    return y < png + hauteur_pong / 2 and y > png - hauteur_pong / 2 and x - rayon_balle < distance_pong_bord + largeur_pong / 2 and x - rayon_balle > distance_pong_bord - largeur_pong / 2


def deplacement_balle(position_balle, direction_balle):
    x, y = position_balle
    dx, dy = direction_balle
    return x + dx, y + dy


def change_direction_pong2(touche):
    if touche == "Up":
        return -5
    elif touche == "Down":
        return 5



def detection_bord(position_balle, direction_balle):
    x, y = position_balle  
    dx, dy = direction_balle  
    if int(y) not in range(hauteur_fenetre):        
        dy *= -1.3
        dx *= 1.3
    return dx, dy


def detection_sortie(position_balle):
    x, y = position_balle  
    if int(x) in range(0, largeur_fenetre):
        return "continue"
    elif x > largeur_fenetre:
        return "pong2"
    return "pong1" 
    

def deplacement_pong(position_pong, direction_pong):
    newpos = position_pong + direction_pong
    if newpos < 0:
        return 0
    elif newpos > hauteur_fenetre:
        return hauteur_fenetre
    else: 
        return newpos


def fin_de_jeu(sortie):
    return sortie != "continue"


def affiche_victoire(sortie):
    qt = rj = False
    if sortie=="pong1":
        texte(100, 100, "vous avez gagné!")

    else:
        texte(100, 100, "vous avez perdu!")



def afficher_pour_ia():
    efface_tout()  
    affiche_pong(position_pong1, "gauche")  
    affiche_pong(position_pong2, "droite")  
    affiche_balle(position_balle)  
    mise_a_jour()



def game():
    global position_balle, direction_balle, position_pong1, position_pong2
    direction_balle = (5, 0.5)  
    position_balle = (320, 240)  
    position_pong1 = 240
    position_pong2 = 240
 
    jouer = True
    while jouer:
        efface_tout()  
        affiche_pong(position_pong1, "gauche")  
        affiche_pong(position_pong2, "droite")  
        affiche_balle(position_balle)  
        mise_a_jour()

        direction_pong2 = 0  

        ev = donne_ev()  
        ty = type_ev(ev)  
        if ty == 'Quitte':
            break
        elif ty == 'Touche':  
            direction_pong2 = change_direction_pong2(touche(ev))
            
        position_pong1 = mouvement_ordi(position_balle, position_pong1)
        position_pong2 = deplacement_pong(position_pong2, direction_pong2)
        direction_balle = detection_impact_pong(position_pong1, position_pong2, position_balle, direction_balle)
        direction_balle = detection_bord(position_balle, direction_balle)
        sortie = detection_sortie(position_balle)
        position_balle = deplacement_balle(position_balle, direction_balle)
        jouer = not fin_de_jeu(sortie)
        sleep(1 / framerate)

    affiche_victoire(sortie)
    sleep(1)
    return 1 if sortie == "pong1" else 0

def jouer():
    cree_fenetre(largeur_fenetre, hauteur_fenetre)
    texte(10, 10, "Pong, contre une IA.\nattention: l'ia est encore très instable en ce moment.\n(clic gauche pour commencer)")
    mise_a_jour()
    attend_clic_gauche()
    game()
    ferme_fenetre()

veut_jouer = True
if __name__ == "__main__":
    print("ATTENTION: le jeu a été beaucoup modifié de sa version originale. De plus, il est possible que le jeu soit gourmand en ressources.")

    choix_ia = input("Le jeu dispose de 2 IA: '1': algorythme (stable)\n'2'IA(instable)\n>>")
    if choix_ia=="2":
        print("choisi: IA")
        mouvement_ordi = mouvement_ordi_IA
    else:
        print("choix invalide: algo choisi.")
        mouvement_ordi = mouvement_ordi_ALGO
    while veut_jouer:
        reset()
        jouer()
        veut_jouer = not input("q pour quitter, rejoue sinon ")=="q"

    
    print("merci d'avoir joué au jeu!")

