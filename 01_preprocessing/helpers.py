from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.remote.file_detector import LocalFileDetector
import logging
from pathlib import Path
import os
import requests
import json

try:
    seleniumhubhost = os.environ['SELENIUM_HUB_HOST']
except:
    seleniumhubhost = 'selenium-hub2'

seleniumhuburl  = f'http://{seleniumhubhost}:4444/wd/hub'

logging.basicConfig(filename=Path('.')/'log.log',
                    level=logging.ERROR, format='%(asctime)s %(message)s',
                    datefmt='%m/%d/%Y %I:%M:%S %p'
                    )

def get_driver(args):
    options = webdriver.ChromeOptions()
    driver = webdriver.Remote(seleniumhuburl,
                              options=options)
    driver.file_detector = LocalFileDetector()
    driver.implicitly_wait(10)
    driver.get(args.url)
    return driver

def login(driver,args):
    try:
        idbox = driver.find_element(by = By.NAME, value='Email')
        pwbox = driver.find_element(by = By.NAME, value='Password')
        idbox.clear()
        idbox.send_keys(args.id)
        pwbox.clear()
        pwbox.send_keys(args.pw)
        pwbox.submit()
        return True
    except:
        return False

def get_driver_and_login(args, max_retries = 10):
    retry = 0
    while retry<max_retries:
        log_it('getting driver and logging in')
        driver = get_driver(args)
        suc=login(driver,args)
        
        if suc: return driver
        else:
            driver.close()
            driver.quit()
        time.sleep(60)
        retry += 1
    assert False, f'could not get access to {args.url}'

def log_it(*args):
    args = [str(a) for a in args]
    logging.error(' '.join(args))
    print(*args)

def clear_sessions(session_id=None):
    """
    Here we query and delete orphan sessions
    docs: https://www.selenium.dev/documentation/grid/advanced_features/endpoints/
    :return: None
    """
    url = f"http://{seleniumhubhost}:4444"
    if not session_id:
        # delete all sessions
        r = requests.get("{}/status".format(url))
        data = json.loads(r.text)
        for node in data['value']['nodes']:
            for slot in node['slots']:
                if slot['session']:
                    id = slot['session']['sessionId']
                    r = requests.delete("{}/session/{}".format(url, id))
    else:
        # delete session from params
        r = requests.delete("{}/session/{}".format(url, session_id))
