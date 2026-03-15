import openai
from utils import read_file, write_append_file
key = 'your_key'
openai.api_key = key

def gpt_query(gpt_input, idx):
    '''
    :param gpt_input: A query including the prompt.
    :return: Reply content from GPT-3.5.
    '''
    print(gpt_input)
    completion = None
    while completion is None:

        try:
            print('\n' + str(idx))
            completion = openai.ChatCompletion.create(
                model='gpt-3.5-turbo',
                messages=[{'role': 'user', 'content': gpt_input}],
                temperature=1.0
            )
        except Exception as e:
            print(e)
            print('Failed on %s...' % idx)
        continue
    reply_content = completion.choices[0].message.content
    return reply_content


if __name__ == '__main__':
    data_list = ['MBPP', 'CoNaLa', 'CodeAlpaca', 'DS1000', 'ODEX']
    for data in data_list:
        content = read_file('/path/to/the/Query_data/%s.txt' % data).split('\n')
        for idx, line in enumerate(content):
            answer = gpt_query(line, idx)
            print(answer)
            single_line = answer.replace('\n', '')
            write_append_file('/path/to/the/Query_data/%s_GPT_Score.txt' % data, single_line)

