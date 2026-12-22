# 10 worst failures (most confident first)

| # | id | job | input | problem | model | gold | conf |
|---|---|---|---|---|---|---|---|
| 1 | u000064 | B | hotel name for Shimla Wanderlust 3* | missed gold fact | No package here matches the number of days you asked for. | The 3-star option of Shimla Wanderlust uses Amber Manor Shimla [p_5001]. | 0.85 |
| 2 | u000192 | B | Which hotel is in the 3 star option of Jim Corbett Odyssey? | missed gold fact | No package here matches the number of days you asked for. | The 3-star option of Jim Corbett Odyssey uses Amber Haveli Jim Corbett [p_5010]. | 0.85 |
| 3 | u000106 | B | Dharamshala Sojourn 1N 2D 5 star ka price? | missed gold fact | I am unsure: these package records do not support an answer. Please check with our team. | The 5-star price of Dharamshala Sojourn 1N 2D is not available yet, so the price is to be confirmed [p_5052]. | 0.84 |
| 4 | u000175 | B | budget 15k, options? | missed gold fact | No package here matches the number of days you asked for. | Varkala Sojourn 2N 3D starts at ₹10,000 per adult for the 3-star stay [p_5125]. | 0.81 |
| 5 | u000127 | B | Mahabaleshwar Panorama 8N 9D vs Mahabaleshwar Rendezvous 3N 4D, 5 star? | missed gold fact | I am unsure: these package records do not support an answer. Please check with our team. | The 5-star option of Mahabaleshwar Panorama 8N 9D costs ₹31,500 per adult [p_5378]. The 5-star option of Mahabaleshwar Rendezvous 3N 4D costs ₹17,500 per adult [p_5118]. Mahabaleshwar Panorama 8N 9D is 9 days and Mahabal | 0.80 |
| 6 | u000020 | B | Compare Rameswaram Odyssey 2N 3D and Kodaikanal Panorama 6N 7D for 4 star | missed gold fact | I am unsure: these package records do not support an answer. Please check with our team. | The 4-star option of Rameswaram Odyssey 2N 3D costs ₹14,500 per adult [p_5045]. The 4-star option of Kodaikanal Panorama 6N 7D costs ₹25,000 per adult [p_5079]. Rameswaram Odyssey 2N 3D is 3 days and Kodaikanal Panorama  | 0.77 |
| 7 | u000121 | B | Is there a 6 day trip to Udaipur? | missed gold fact | No package here matches the number of days you asked for. | Yes, Udaipur Rendezvous is a 6-day trip [p_5391]. | 0.73 |
| 8 | u000383 | B | 75k ke andar kya hai? | missed gold fact | No package here matches the number of days you asked for. | Hampi Journey starts at ₹10,000 per adult for the 3-star stay [p_5032]. Hampi Odyssey 5N 6D starts at ₹17,000 per adult for the 3-star stay [p_5044]. Hampi Sojourn 6N 7D starts at ₹20,500 per adult for the 3-star stay [p | 0.72 |
| 9 | u000135 | B | any 7-day Phuket plan? | missed gold fact | No package here matches the number of days you asked for. | No package here matches the number of days you asked for. The closest is Phuket Sojourn 4N 5D, which is 5 days, shorter than you asked [p_5210]. | 0.72 |
| 10 | u000330 | B | any 4-day Singapore plan? | missed gold fact | No package here matches the number of days you asked for. | No package here matches the number of days you asked for. The closest is Singapore Rendezvous, which is 5 days, longer than you asked [p_5198]. | 0.72 |

367 failures in total. Why each happened: see REPORT.md, Part 5.
